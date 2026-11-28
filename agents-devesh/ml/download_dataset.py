"""Access the official Sen1Floods11 hand-labelled Sentinel-1 benchmark.

The source of truth is the public Cloud to Street GCS bucket, not a mirror.
By default this script only retrieves the three small official split manifests.
It never downloads GeoTIFF imagery unless ``--download`` is explicitly supplied.

Usage:
    python agents-devesh/ml/download_dataset.py --probe-only
    python agents-devesh/ml/download_dataset.py --download --max-per-split 2
    # Sentinel-2 L1C chips (13 bands) for the same official manifests + event metadata
    python agents-devesh/ml/download_dataset.py --download --modalities S2Hand --metadata
"""

import argparse
import csv
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from pathlib import Path


GCS_BASE_URL = "https://storage.googleapis.com/sen1floods11/v1.1"
HAND_LABELLED_ROOT = "data/flood_events/HandLabeled"
# Hand-labelled modalities. Default download keeps the original S1 + label behaviour.
MODALITY_SUFFIXES = {
    "S1Hand": "_S1Hand.tif",
    "LabelHand": "_LabelHand.tif",
    "S2Hand": "_S2Hand.tif",
}
DEFAULT_MODALITIES = ["S1Hand", "LabelHand"]
EVENT_METADATA_PATH = "Sen1Floods11_Metadata.geojson"
SPLIT_MANIFESTS = {
    "train": "splits/flood_handlabeled/flood_train_data.csv",
    "valid": "splits/flood_handlabeled/flood_valid_data.csv",
    "test": "splits/flood_handlabeled/flood_test_data.csv",
}


def fetch_url(url: str, timeout: int = 60) -> bytes:
    """Fetch a public official dataset resource or raise a clear error."""
    request = urllib.request.Request(url, headers={"User-Agent": "AgroPilot-AI/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not access {url}: {exc}") from exc


def read_official_split(split: str) -> list[tuple[str, str]]:
    """Return S1/label filename pairs from an official split manifest."""
    try:
        manifest_path = SPLIT_MANIFESTS[split]
    except KeyError as exc:
        raise ValueError(f"Unknown split: {split}") from exc

    content = fetch_url(f"{GCS_BASE_URL}/{manifest_path}").decode("utf-8")
    rows = list(csv.reader(io.StringIO(content)))
    pairs: list[tuple[str, str]] = []
    for row_number, row in enumerate(rows, start=1):
        if len(row) != 2:
            raise ValueError(f"{split} manifest row {row_number} has {len(row)} columns, expected 2")
        s1_name, label_name = row
        if (Path(s1_name).name != s1_name or Path(label_name).name != label_name or
                not s1_name.endswith("_S1Hand.tif") or
                not label_name.endswith("_LabelHand.tif")):
            raise ValueError(f"Unexpected filename at {split} manifest row {row_number}: {row}")
        pairs.append((s1_name, label_name))
    return pairs


def download_file(url: str, destination: Path, timeout: int = 60) -> bool:
    """Download one file atomically, retaining an already-complete file."""
    if destination.exists():
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        temporary.write_bytes(fetch_url(url, timeout=timeout))
        temporary.replace(destination)
        return True
    except (OSError, RuntimeError) as exc:
        print(f"  FAILED {destination.name}: {exc}")
        temporary.unlink(missing_ok=True)
        return False


def fetch_manifests(data_dir: Path, splits: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Retrieve, validate, and save official split manifests (small CSV metadata)."""
    manifest_dir = data_dir / "splits"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    all_pairs: dict[str, list[tuple[str, str]]] = {}
    for split in splits:
        pairs = read_official_split(split)
        all_pairs[split] = pairs
        csv_path = manifest_dir / Path(SPLIT_MANIFESTS[split]).name
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(pairs)
        print(f"{split}: {len(pairs)} official pairs -> {csv_path}")
    return all_pairs


def modality_filename(s1_name: str, modality: str) -> str:
    """Map an official manifest S1 filename to the same chip's file for ``modality``."""
    if modality not in MODALITY_SUFFIXES:
        raise ValueError(f"Unknown modality: {modality}")
    return s1_name.replace("_S1Hand.tif", MODALITY_SUFFIXES[modality])


def download_event_metadata(data_dir: Path) -> bool:
    """Download official per-event metadata (S1/S2 acquisition dates, orbit)."""
    return download_file(f"{GCS_BASE_URL}/{EVENT_METADATA_PATH}",
                         data_dir / "metadata" / EVENT_METADATA_PATH)


def download_sen1floods11(data_dir: Path, splits: list[str],
                           max_per_split: int | None,
                           modalities: list[str] | None = None,
                           workers: int = 1) -> dict[str, int]:
    """Download an explicit, bounded selection of official hand-labelled chips.

    Files that already exist locally are kept and not re-downloaded.
    """
    modalities = list(modalities or DEFAULT_MODALITIES)
    pairs_by_split = fetch_manifests(data_dir, splits)
    statistics = {"requested_chips": 0, "failures": 0}
    statistics.update({f"{m}_ok": 0 for m in modalities})

    jobs: list[tuple[str, str, Path]] = []
    for split, pairs in pairs_by_split.items():
        selected_pairs = pairs if max_per_split is None else pairs[:max_per_split]
        print(f"Downloading {len(selected_pairs)} {split} chips {modalities} from the official GCS bucket")
        for s1_name, _label_name in selected_pairs:
            statistics["requested_chips"] += 1
            for modality in modalities:
                name = modality_filename(s1_name, modality)
                jobs.append((modality, f"{GCS_BASE_URL}/{HAND_LABELLED_ROOT}/{modality}/{name}",
                             data_dir / modality / name))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(lambda job: download_file(job[1], job[2]), jobs))
    for (modality, _url, _dest), ok in zip(jobs, results):
        statistics[f"{modality}_ok"] += int(ok)
        statistics["failures"] += int(not ok)

    manifest_name = ("download_manifest.json" if modalities == DEFAULT_MODALITIES
                     else f"download_manifest_{'_'.join(modalities)}.json")
    (data_dir / manifest_name).write_text(
        json.dumps({"source": "official Sen1Floods11 GCS v1.1", "splits": splits,
                    "modalities": modalities, "max_per_split": max_per_split,
                    "statistics": statistics}, indent=2),
        encoding="utf-8",
    )
    return statistics


def main() -> int:
    parser = argparse.ArgumentParser(description="Access official Sen1Floods11 hand-labelled data")
    parser.add_argument("--data-dir", default="agents-devesh/ml/data")
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLIT_MANIFESTS),
                        default=["train", "valid", "test"])
    parser.add_argument("--max-per-split", type=int, default=None,
                        help="Limit GeoTIFF pairs per split; use this for the first smoke download")
    parser.add_argument("--download", action="store_true",
                        help="Actually download GeoTIFF pairs; otherwise only manifests are retrieved")
    parser.add_argument("--modalities", nargs="+", choices=sorted(MODALITY_SUFFIXES),
                        default=DEFAULT_MODALITIES,
                        help="Hand-labelled folders to download (default: S1Hand LabelHand)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel download threads (each file is still written atomically)")
    parser.add_argument("--metadata", action="store_true",
                        help="Also download the official per-event metadata GeoJSON")
    parser.add_argument("--probe-only", action="store_true",
                        help="Compatibility alias for manifest-only access")
    args = parser.parse_args()

    if args.max_per_split is not None and args.max_per_split < 1:
        parser.error("--max-per-split must be at least 1")
    if args.download and args.probe_only:
        parser.error("--download and --probe-only cannot be used together")

    data_dir = Path(args.data_dir)
    if args.download:
        statistics = download_sen1floods11(data_dir, args.splits, args.max_per_split,
                                           args.modalities, args.workers)
        print(f"Download statistics: {statistics}")
    else:
        pairs_by_split = fetch_manifests(data_dir, args.splits)
        print(f"Manifest-only access complete: {sum(map(len, pairs_by_split.values()))} pairs.")
        print("No GeoTIFF imagery was downloaded. Use --download only after runtime verification.")
    if args.metadata:
        print(f"Event metadata: {'OK' if download_event_metadata(data_dir) else 'FAILED'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
