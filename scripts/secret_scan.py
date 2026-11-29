#!/usr/bin/env python3
"""Block credentials from entering the AgroPilot AI repository.

Dependency-free (standard library only) so it runs on every teammate's
machine and in CI.

Usage
-----
  python scripts/secret_scan.py --staged     # files staged for commit (pre-commit hook)
  python scripts/secret_scan.py --push       # commits about to be pushed (pre-push hook, reads stdin)
  python scripts/secret_scan.py --all        # every tracked file in the working tree
  python scripts/secret_scan.py --history    # every commit on every branch
  python scripts/secret_scan.py FILE [FILE...]

Exit code 1 means something that looks like a secret was found.

False positive?  Add the comment ``secret-scan: allow`` on the same line, or
use an obvious placeholder value such as ``your-key-here`` / ``CHANGE_ME``.
Never bypass a real finding: rotate the key instead (see
docs/development/SECRETS_POLICY.md).
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable, Iterator

MAX_SCAN_BYTES = 2_000_000
ALLOW_MARKER = "secret-scan: allow"
ZERO_SHA = "0" * 40

# ---------------------------------------------------------------------------
# File names that must never be committed, whatever they contain.
# ---------------------------------------------------------------------------
BLOCKED_NAME_PATTERNS = (
    ".env",
    ".env.*",
    "*.env",
    ".envrc",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.ppk",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "credentials",
    "credentials.*",
    "*credentials*.csv",
    "*accesskeys*.csv",
    "rootkey.csv",
    "*.tfstate",
    "*.tfstate.*",
    "*.tfvars",
    ".netrc",
    "_netrc",
    ".pypirc",
    "client_secret*.json",
    "service-account*.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    ".secrets",
    "secrets.toml",
)
ALLOWED_NAME_PATTERNS = (
    ".env.example",
    ".env.sample",
    ".env.template",
    "*.env.example",
    "*.tfvars.example",
    "*.pub",
)
BLOCKED_DIR_PARTS = (".aws", ".ssh", ".gnupg")

# ---------------------------------------------------------------------------
# Content rules: (rule id, compiled regex, index of the group holding the secret)
# ---------------------------------------------------------------------------
_RULES_SRC = (
    ("aws-access-key-id", r"\b((?:AKIA|ASIA|ABIA|ACCA|A3T[A-Z0-9])[A-Z0-9]{16})\b", 1),
    (
        "aws-secret-access-key",
        r"(?i)aws.{0,24}(?:secret|private).{0,24}?[\s'\"=:]+\s*['\"]?([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])",
        1,
    ),
    ("aws-session-token", r"(?i)aws_?session_?token['\"]?\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{40,})", 1),
    (
        "private-key-block",
        r"(-----BEGIN (?:RSA |DSA |EC |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----)",
        1,
    ),
    ("github-token", r"\b((?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,})\b", 1),
    ("github-fine-grained-token", r"\b(github_pat_[A-Za-z0-9_]{60,})\b", 1),
    ("google-api-key", r"\b(AIza[0-9A-Za-z_\-]{35})\b", 1),
    ("slack-token", r"\b(xox[abposr]-[A-Za-z0-9-]{10,})\b", 1),
    ("slack-webhook", r"(https://hooks\.slack\.com/services/T[A-Za-z0-9]+/B[A-Za-z0-9]+/[A-Za-z0-9]+)", 1),
    ("openai-anthropic-key", r"\b(sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{32,})\b", 1),
    ("huggingface-token", r"\b(hf_[A-Za-z0-9]{34,})\b", 1),
    ("stripe-key", r"\b((?:sk|rk)_(?:live|test)_[A-Za-z0-9]{20,})\b", 1),
    ("telegram-bot-token", r"\b(\d{8,10}:AA[A-Za-z0-9_-]{33})\b", 1),
    ("azure-sas-signature", r"[?&]sig=([A-Za-z0-9%+/=]{30,})", 1),
    ("url-with-password", r"\b[a-z][a-z0-9+.-]{1,20}://[^\s/:@'\"]{1,64}:([^\s/:@'\"]{6,128})@[^\s/'\"]+", 1),
    (
        "generic-secret-assignment",
        r"(?i)\b(?:api[_-]?key|secret[_-]?key|secret|client[_-]?secret|access[_-]?token|auth[_-]?token|"
        r"bearer[_-]?token|password|passwd|pwd|db[_-]?pass(?:word)?|private[_-]?key)\b['\"]?\s*[:=]\s*"
        r"['\"]([^'\"\s]{12,})['\"]",
        1,
    ),
    (
        "generic-secret-env-line",
        r"(?im)^\s*(?:export\s+)?[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY)"
        r"[A-Z0-9_]*\s*=\s*['\"]?([^\s'\"#]{8,})",
        1,
    ),
)
RULES = tuple((rid, re.compile(src), grp) for rid, src, grp in _RULES_SRC)

PLACEHOLDER_HINTS = (
    "example",
    "placeholder",
    "your",
    "xxxx",
    "****",
    "changeme",
    "change_me",
    "dummy",
    "sample",
    "redacted",
    "replace",
    "<",
    "${",
    "{{",
    "%(",
    "os.environ",
    "getenv",
    "process.env",
    "secrets.",
    "notreal",
    "not-real",
    "fake",
)


@dataclass(frozen=True)
class Finding:
    location: str
    rule: str
    preview: str

    def render(self) -> str:
        return f"  {self.location}  [{self.rule}]  {self.preview}"


def _redact(value: str) -> str:
    value = value.strip()
    if len(value) <= 8:
        return value[:2] + "****"
    return value[:4] + "****" + value[-2:]


def _looks_like_placeholder(value: str) -> bool:
    low = value.lower()
    if any(h in low for h in PLACEHOLDER_HINTS):
        return True
    if len(set(value)) <= 3:  # e.g. "aaaaaaaaaaaa" or "000000000000"
        return True
    return False


def blocked_filename(path: str) -> bool:
    p = PurePosixPath(path.replace("\\", "/"))
    name = p.name.lower()
    if any(fnmatch.fnmatch(name, pat) for pat in ALLOWED_NAME_PATTERNS):
        return False
    if any(part in BLOCKED_DIR_PARTS for part in p.parts[:-1]):
        return True
    return any(fnmatch.fnmatch(name, pat) for pat in BLOCKED_NAME_PATTERNS)


def scan_text(text: str, label: str, line_offset: int = 0, line_numbers: list[int] | None = None) -> list[Finding]:
    findings: list[Finding] = []
    for idx, line in enumerate(text.splitlines()):
        if ALLOW_MARKER in line:
            continue
        lineno = line_numbers[idx] if line_numbers and idx < len(line_numbers) else idx + 1 + line_offset
        for rule_id, regex, group in RULES:
            for match in regex.finditer(line):
                secret = match.group(group) or ""
                if rule_id != "private-key-block" and _looks_like_placeholder(secret):
                    continue
                if rule_id.startswith("generic") and _looks_like_code_reference(secret):
                    continue
                findings.append(Finding(f"{label}:{lineno}", rule_id, _redact(secret)))
    return findings


def _looks_like_code_reference(value: str) -> bool:
    # Values like settings.API_KEY, get_token(), $VAR, None, true are not literals.
    if value.startswith(("$", "%", "@")):
        return True
    if "(" in value or value.lower() in {"none", "null", "true", "false"}:
        return True
    return False


def scan_blob(data: bytes, label: str) -> list[Finding]:
    if b"\x00" in data[:8192] or len(data) > MAX_SCAN_BYTES:
        return []
    return scan_text(data.decode("utf-8", errors="replace"), label)


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------
def _git(*args: str, binary: bool = False) -> bytes | str:
    out = subprocess.run(["git", *args], check=True, capture_output=True)
    return out.stdout if binary else out.stdout.decode("utf-8", errors="replace")


def staged_files() -> list[str]:
    raw = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z", binary=True)
    return [p for p in raw.decode("utf-8", errors="replace").split("\x00") if p]


def tracked_files() -> list[str]:
    raw = _git("ls-files", "-z", binary=True)
    return [p for p in raw.decode("utf-8", errors="replace").split("\x00") if p]


def scan_paths_from_index(paths: Iterable[str]) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        if blocked_filename(path):
            findings.append(Finding(path, "blocked-filename", "this file type must never be committed"))
            continue
        try:
            data = _git("show", f":{path}", binary=True)
        except subprocess.CalledProcessError:
            continue
        findings.extend(scan_blob(data, path))
    return findings


def scan_working_files(paths: Iterable[str]) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        if blocked_filename(path):
            findings.append(Finding(path, "blocked-filename", "this file type must never be committed"))
            continue
        try:
            with open(path, "rb") as fh:
                data = fh.read(MAX_SCAN_BYTES + 1)
        except OSError:
            continue
        findings.extend(scan_blob(data, path))
    return findings


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _iter_log_patches(rev_args: list[str]) -> Iterator[tuple[str, str, list[str], list[int]]]:
    """Yield (commit, path, added_lines, line_numbers) for every file in the given revisions."""
    raw = _git("log", "-p", "--no-color", "--unified=0", "--no-ext-diff", "--format=@@COMMIT %H", *rev_args)
    commit, path = "", ""
    added: list[str] = []
    numbers: list[int] = []
    next_line = 0

    def flush() -> Iterator[tuple[str, str, list[str], list[int]]]:
        if path:
            yield commit, path, list(added), list(numbers)

    for line in raw.splitlines():
        if line.startswith("@@COMMIT "):
            yield from flush()
            commit, path, added, numbers = line.split()[1][:10], "", [], []
        elif line.startswith("diff --git "):
            yield from flush()
            path, added, numbers = "", [], []
        elif line.startswith("+++ "):
            target = line[4:].strip()
            path = target[2:] if target.startswith("b/") else ("" if target == "/dev/null" else target)
        elif line.startswith("@@"):
            m = _HUNK_RE.match(line)
            next_line = int(m.group(1)) if m else 0
        elif line.startswith("+") and path:
            added.append(line[1:])
            numbers.append(next_line)
            next_line += 1
    yield from flush()


def scan_revisions(rev_args: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for commit, path, added, numbers in _iter_log_patches(rev_args):
        label = f"{commit}:{path}"
        if blocked_filename(path):
            findings.append(Finding(label, "blocked-filename", "this file type must never be committed"))
            continue
        findings.extend(scan_text("\n".join(added), label, line_numbers=numbers))
    return findings


def push_revisions_from_stdin(stdin: Iterable[str]) -> list[list[str]]:
    ranges: list[list[str]] = []
    for line in stdin:
        parts = line.split()
        if len(parts) != 4:
            continue
        _local_ref, local_sha, _remote_ref, remote_sha = parts
        if local_sha == ZERO_SHA:
            continue  # branch deletion
        if remote_sha == ZERO_SHA:
            ranges.append([local_sha, "--not", "--remotes"])
        else:
            ranges.append([f"{remote_sha}..{local_sha}"])
    return ranges


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="scan files staged for commit")
    mode.add_argument("--push", action="store_true", help="scan commits being pushed (pre-push stdin)")
    mode.add_argument("--all", action="store_true", help="scan all tracked files")
    mode.add_argument("--history", action="store_true", help="scan every commit on every branch")
    parser.add_argument("files", nargs="*", help="explicit files to scan")
    args = parser.parse_args(argv)

    if args.staged:
        findings, scope = scan_paths_from_index(staged_files()), "staged changes"
    elif args.push:
        findings, scope = [], "commits being pushed"
        for rev in push_revisions_from_stdin(sys.stdin):
            findings.extend(scan_revisions(rev))
    elif args.all:
        findings, scope = scan_working_files(tracked_files()), "tracked files"
    elif args.history:
        findings, scope = scan_revisions(["--all"]), "full git history"
    elif args.files:
        findings, scope = scan_working_files(args.files), "given files"
    else:
        parser.print_help()
        return 2

    if not findings:
        print(f"secret-scan: no credentials found in {scope}.")
        return 0

    print(f"secret-scan: BLOCKED — {len(findings)} possible credential(s) in {scope}:", file=sys.stderr)
    for finding in findings:
        print(finding.render(), file=sys.stderr)
    print(
        "\nRemove the secret (keep it in your local .env or AWS profile instead) and try again.\n"
        "If a real key was ever committed or pushed, ROTATE it in the provider console now.\n"
        f"Genuine false positive? add '{ALLOW_MARKER}' as a comment on that line.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
