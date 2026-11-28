# AgroPilot AI — Claude Code Project Instructions

## 1. Mandatory Instructions

Before starting any task:

1. Read the root `AGENTS.md` completely.
2. Read this `CLAUDE.md`.
3. Follow `AGENTS.md` as the primary source of project-wide rules.
4. Inspect the actual repository structure, current Git branch and `git status`.
5. Read relevant project documentation before changing code.

If instructions conflict, follow `AGENTS.md` and flag the conflict.

Do not assume that a feature exists just because it appears in a plan or an earlier conversation.

## 2. Project Context

AgroPilot AI is a satellite-based crop-risk advisory system designed for small Indian farms.

The initial MVP focuses on paddy fields in the Cauvery Delta region of Tamil Nadu.

The system aims to:

- Analyse Sentinel-1 radar imagery for surface-water and inundation indicators.
- Analyse Sentinel-2 optical imagery for vegetation indicators such as NDVI.
- Combine satellite, geospatial and weather evidence.
- Produce understandable farmer-facing reports in English and Tamil.

The system must distinguish between surface-water detection and actual crop-flood-damage assessment. A water segmentation prediction alone does not prove crop damage.

The LLM is responsible for explaining validated evidence and assisting with language generation. It must never invent or calculate satellite measurements.

## 3. Team Structure and Ownership

My assigned module is:

`agents-devesh/`

Team ownership:

- Amit: `backend-amit/` and `infrastructure-amit/`
- Snehendu: `geospatial-snehendu/`
- Mehul: `frontend-mehul/`
- Devesh: `agents-devesh/`

Other folders may contain dependencies or interfaces needed for integration. Do not modify teammate-owned folders or shared contracts without explicit coordination and approval.

Development documentation that may be updated when relevant:

- `docs/development/HANDOFF.md`
- `docs/development/TASK_TRACKER.md`
- `docs/development/PROJECT_STATUS.md`
- `docs/development/DATA_AUDIT_AND_ML_DATASETS.md`

## 4. Current AI/ML Implementation — Starting Context

The following is the latest reported implementation status. Verify it against the actual files and artifacts before relying on it.

### Existing agent pipeline

The `agents-devesh/` module already contains:

- Typed evidence schemas and enums.
- Input validation and evidence normalization.
- Deterministic farmer report generation in English and Tamil.
- LLM provider interface and unavailable-provider fallback.
- A placeholder Bedrock provider.
- Output validation to prevent unsupported numerical claims, disease diagnosis and chemical prescriptions.
- An orchestrator using `run_agent_pipeline(...)`.
- Open-Meteo weather integration.
- Synthetic-data detection and production-mode safeguards.

The Bedrock implementation is a placeholder unless the repository proves otherwise. Do not claim that a real Bedrock model is integrated or operational without verifying it.

### Existing Sentinel-1 ML model

A U-Net segmentation model has been implemented and trained using the official Sen1Floods11 hand-labelled dataset.

Reported configuration:

- Input: Sentinel-1 VV and VH channels.
- Architecture: U-Net.
- Base channels: 32.
- Four levels.
- Approximately 7.76 million parameters.
- Training crops: 256 × 256.
- Batch size: 2.
- Seed: 42.
- GPU: NVIDIA RTX 4050 Laptop GPU.
- CUDA-enabled PyTorch environment.
- Nodata label `-1` excluded from loss and evaluation.

Reported usable dataset split:

- 251 training chips.
- 86 validation chips.
- 89 test chips.
- Splits are disjoint.
- All-nodata chips are excluded.

### Important correction to the first training experiment

The original training script reportedly hardcoded `augment=True`. Therefore, the initial baseline and the first augmented run were not a valid comparison.

A proper no-augmentation baseline was subsequently trained with `--no-augment`.

Reported results:

| Metric | No augmentation | Augmentation |
|---|---:|---:|
| Best validation IoU | 0.5000 | 0.5071 |
| Best validation Dice | 0.6667 | 0.6730 |
| Test IoU | 0.5333 | 0.5402 |
| Test Dice | 0.6956 | 0.7015 |
| Test precision | 0.5757 | 0.5916 |
| Test recall | 0.8787 | 0.8615 |
| Best validation epoch | 10 | 15 |

These numbers are reported by the previous development agent. Independently inspect the saved metrics before using them in documentation or making further claims.

The test split has already been evaluated for these experiments. Do not use it for further hyperparameter tuning, model selection or repeated experimentation. Use validation data for development decisions.

### Reported model artifacts

Inspect these locations:

- `agents-devesh/ml/checkpoints/unet_best.pt`
- `agents-devesh/ml/checkpoints/exp1_no_aug/`
- `agents-devesh/ml/checkpoints/exp2_augmented/`
- `agents-devesh/ml/checkpoints/exp2_augmented/eval/`
- `agents-devesh/ml/checkpoints/`

The augmented model was reported as the preferred current baseline. Verify its checkpoint and metrics before using it.

### Existing ML infrastructure

The ML module reportedly includes:

- U-Net implementation.
- Sen1Floods11 dataset loading.
- Geometric data augmentation.
- Training and validation pipeline.
- Masked BCE + Dice loss.
- Evaluation metrics.
- Prediction visualizations.
- Checkpoint saving.
- ML pipeline unit tests.

Do not rewrite these components without a specific technical reason.

## 5. Sentinel-2 Is a Major Remaining Priority

The current trained segmentation model uses Sentinel-1 only.

Sentinel-2 integration is not yet confirmed complete.

The intended Sentinel-2 work includes:

- Finding and inspecting the available Sentinel-2 data and labels.
- Loading appropriate optical bands, particularly Red (B4) and Near Infrared (B8).
- Applying correct scaling and nodata handling.
- Calculating NDVI:

  `NDVI = (B8 - B4) / (B8 + B4)`

- Handling cloud and invalid-pixel masks.
- Ensuring spatial and temporal compatibility with Sentinel-1.
- Preserving data provenance and acquisition dates.
- Comparing Sentinel-1-only and combined Sentinel-1 + Sentinel-2 approaches.

Do not assume that every Sentinel-1 chip has a usable matching Sentinel-2 observation.

Do not silently replace missing or cloudy optical data with fabricated values.

Do not assume that simply adding NDVI as another input channel will improve the model. Establish a valid data pipeline and conduct controlled experiments.

## 6. Development Rules

For substantial tasks:

1. Inspect existing code and documentation.
2. Identify the precise objective.
3. Check dependencies and existing interfaces.
4. Implement the feature in the correct owned module.
5. Add meaningful tests for new functionality.
6. Run relevant tests and actual workflows.
7. Inspect generated artifacts and outputs.
8. Update documentation with real results.

Prefer completing meaningful implementation work over repeatedly running redundant tests.

Do not stop at producing a plan when the requested implementation can safely be completed.

Do not ask for approval for every harmless, reversible operation such as reading files, inspecting code, creating owned-module files, or running local tests.

Ask before:
- Destructive or irreversible changes.
- Changes to shared contracts or teammate-owned modules.
- Major architecture changes.
- Paid cloud resources or services.
- Credential, account or access changes.
- Git operations that publish or alter shared history.

## 7. Data, ML and Scientific Integrity

- Never invent satellite measurements, labels, weather data or model results.
- Never use an LLM to calculate NDVI, IoU, rainfall or other numerical indicators.
- Preserve nodata and cloud masks.
- Record data source, acquisition date, preprocessing and provenance.
- Keep training, validation and test splits separate.
- Never tune against the held-out test split.
- Report precision, recall, IoU and Dice together where relevant.
- Inspect prediction visualizations, not just aggregate metrics.
- Distinguish permanent surface water from temporary inundation wherever the labels and data permit.
- Do not describe surface-water segmentation as crop-damage detection.
- Do not diagnose crop diseases or prescribe pesticides.
- Record limitations and uncertainty honestly.

## 8. Hardware and Environment

The development machine reportedly has:

- Windows.
- NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM.
- 8 GB system RAM.
- Python 3.13 virtual environment at `agents-devesh/ml/.venv`.
- PyTorch CUDA-enabled installation.

Verify the actual environment before installing or changing packages.

Use the existing virtual environment whenever possible.

Avoid unnecessary dependency upgrades, especially changes to PyTorch, CUDA or NumPy.

Be mindful of limited system RAM and GPU memory when loading satellite datasets.

Do not relocate the repository. It is maintained in its existing OneDrive workspace.

## 9. Git and Collaboration Safety

- Work on the appropriate assigned feature branch.
- Never directly modify `main` unless explicitly instructed.
- Check branch and working-tree status before beginning.
- Preserve unrelated uncommitted changes.
- Do not overwrite another team member's work.
- Never force-push or rewrite shared history.
- Never commit, push, merge, rebase, reset, clean or deploy without explicit permission.
- Do not delete existing model checkpoints or datasets without approval.

## 10. Documentation and Handoffs

After substantial work, update the relevant documentation.

At minimum, consider:

- `agents-devesh/ml/README.md`
- `docs/development/HANDOFF.md`
- `docs/development/TASK_TRACKER.md`
- `docs/development/PROJECT_STATUS.md`
- `docs/development/DATA_AUDIT_AND_ML_DATASETS.md`

Do not update documents unnecessarily. Keep them consistent with actual implementation.

Before ending a long development session, record:

- What is completed.
- What remains incomplete.
- Files changed.
- Commands executed.
- Actual test and training results.
- Model and dataset artifact locations.
- Known limitations and errors.
- Exact next steps.

Never rely solely on chat history for a handoff.

## 11. Completion Report

At the end of every substantial task, provide:

1. Summary of completed implementation.
2. Files created and modified.
3. Technical decisions and reasoning.
4. Commands and tests actually executed.
5. Actual results, metrics and artifact paths.
6. Remaining issues and limitations.
7. Recommended next substantial task.

Clearly distinguish completed work from planned work.

Never claim success for an operation that was not actually performed.

**Primary objective:** Build a reliable, evidence-driven AI/ML module for AgroPilot AI. Prioritise correct data, reproducible experiments, useful model improvements and successful integration over unnecessary complexity or impressive-looking but unsupported results.