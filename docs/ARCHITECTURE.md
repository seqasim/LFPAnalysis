# LFPAnalysis Architecture

Ground-truth reference for the repository as it exists today (package version `1.1.0`).
This file replaces the older `AI_CONTEXT.md`, `AI_PLAYBOOK.md`, and `REPOSITORY_OVERVIEW.md`.
Canonical **user** documentation is the Jupyter Book under
[`../LFPAnalysisBook/`](../LFPAnalysisBook/); this file is contributor/agent-facing context.

## What this is

A Python library wrapping **MNE-Python** for human intracranial/LFP (iEEG) analysis:
load → reference → artifact-detect → epoch → baseline → spectral/TFR, plus connectivity,
oscillation detection, behavioral synchronization, ROI assignment, and statistics. It is a
research toolkit (not a service), tested with pytest + nox + GitHub Actions, documented as
a Jupyter Book (MyST, `myst.yml`).

## Two-layer architecture (no legacy/advanced wrapper layers)

There is **no** `legacy.py` or `LFPAnalysis.advanced` package — both were deleted as dead
AI-scaffolding wrapper layers. Old notebook call patterns translate by importing the
real utility module directly (e.g. `lfp_preprocess_utils.make_epochs(...)`); see the
migration chapters (`LFPAnalysisBook/20`–`25`).

| Layer | Modules | Role |
|-------|---------|------|
| **Stable dual-spine API** | `config.py`, `builders.py`, `prep.py`, `workflow.py`, `results.py`, `schemas.py`, `validation.py`, `exceptions.py`, `mne_compat.py` | Typed configs, `run_prep` → Epochs handoff → `run_analysis`; `run_pipeline` is a tutorial convenience that runs prep then analysis. |
| **Direct utility modules** | `lfp_preprocess_utils.py`, `oscillation_utils.py`, `analysis_utils.py`, `statistics_utils.py`, `sync_utils.py`, `nlx_utils.py`, `iowa_utils.py` | Site-specific I/O, TFR compute+baseline, connectivity/GCMI, PAC, eBOSC, ROI, permutation/mixed-effects stats. Imported and called directly — no wrapper. |

Public exports live in [`LFPAnalysis/__init__.py`](../LFPAnalysis/__init__.py) (`__all__`).
Utility modules are imported by path (`from LFPAnalysis import lfp_preprocess_utils`), not
re-exported, and have no `__all__` — treat underscore-prefixed helpers as private.

```mermaid
flowchart TD
    subgraph leaf [Leaf: I/O, contracts, MNE compat]
        Types[config/results/schemas/validation/exceptions]
        Compat[mne_compat.py]
        NLX[nlx_utils.py]
        Iowa[iowa_utils.py]
        Sync[sync_utils.py]
    end
    subgraph algo [Direct utility modules]
        PreUtil[lfp_preprocess_utils.py]
        AnaUtil[analysis_utils.py]
        OscUtil[oscillation_utils.py]
        StatUtil[statistics_utils.py]
    end
    subgraph spine [Typed dual-spine orchestration]
        Prep[prep.py]
        Workflow[workflow.py]
        Builders[builders.py]
        Init[__init__.py]
    end
    PreUtil --> Compat & NLX & Iowa & Types
    Workflow --> Types & Compat & NLX & PreUtil & AnaUtil
    Prep --> Types & Sync & Workflow
    Builders --> Types
    Init --> Builders & Prep & Workflow
```

## Core abstractions

**Config dataclasses** (`config.py`, all `@dataclass(slots=True)`): `LoadConfig`,
`ReferenceConfig`, `ArtifactConfig`, `SyncConfig`, `ElectrodeConfig`, `BaselineConfig`,
`EpochConfig`, `SpectralConfig`, `TfrConfig`, composing `PrepConfig`/`AnalysisConfig`, and
flat `PipelineConfig` for the tutorial path.

**Method registries** (`workflow.py`), enforced by `validation.ensure_supported`:

```python
REFERENCE_METHODS = {"none", "bipolar", "wm", "car", "car_trimmed"}
ARTIFACT_METHODS  = {"none", "misc", "ied", "custom"}
BASELINE_METHODS  = {"none", "mean", "ratio", "percent", "zscore",
                     "logratio", "zlogratio", "trialwise", "continuous"}
SPECTRAL_METHODS  = {"none", "psd", "fooof"}
TFR_METHODS       = {"none", "morlet"}
```

`laplacian` is intentionally **not** registered (unimplemented).

**`run_pipeline` stages** (tutorial wrapper = `run_prep` then `run_analysis`):
1. `load_lfp` → `Raw` 2. `preprocess_lfp` → referenced `Raw` 3. `detect_artifacts`
→ `dict[str, DataFrame]` (on referenced continuous data, before epoching) 4. optional
sync + electrode handoff 5. `make_epochs` → optional `Epochs` (+ optional baseline epochs)
6. `run_analysis` on epochs (or continuous fallback): `compute_spectral_features` and/or
`compute_tfr_features` (voltage `baseline_lfp` is not part of this path; TFR baselining
lives in the TFR stage) 7. returns `PipelineResult` (`raw`, `referenced`, `epochs`,
`artifact_tables`, `baseline_summary`, `spectral`, `tfr`, `sync`, `electrode_df`,
`metadata`).

**Stable → utility delegation:** `load_lfp` (neuralynx) → `nlx_utils.parse_subject_nlx_data`;
`preprocess_lfp` (wm/bipolar) → `lfp_preprocess_utils.ref_mne`; `detect_artifacts` (misc/ied) →
`lfp_preprocess_utils.detect_misc_artifacts`/`detect_IEDs`; `baseline_lfp` →
`lfp_preprocess_utils.mean_baseline_time`; `compute_spectral_features` (fooof) →
`analysis_utils.FOOOF_compute_epochs`.

**Exceptions** (`exceptions.py`): `LFPAnalysisError` base; `ConfigurationError` (bad/missing
config or path), `DataContractError` (electrode table missing columns),
`MissingDependencyError` (optional package not installed). Validation lives in
`validation.py`: `ensure_supported`, `ensure_dependency`, `resolve_existing_path`,
`validate_required_columns`, `assert_epochs_match_event_count`.

**Table schemas** (`schemas.py`) — empty tables still carry the full column tuple, never omit
columns: `ARTIFACT_EVENT_COLUMNS`, `BASELINE_SUMMARY_COLUMNS`, `SYNC_SUMMARY_COLUMNS`,
`TFR_METADATA_COLUMNS`, `ELECTRODE_REQUIRED_COLUMNS`/`ELECTRODE_OPTIONAL_COLUMNS`.

## Site branching (MSSM vs Iowa)

| Parameter | MSSM (default) | Iowa (`site="UI"`) |
|-----------|-----------------|---------------------|
| sEEG channel names | `la1`, `rh3`, … (`l`/`r` hemisphere prefix) | `lfpx{N}` |
| Electrode coords | `x`, `y`, `z` | `mni_x`, `mni_y`, `mni_z` |
| WM reference | `manual` + `gm` columns required | `DesikanKilliany` contains `"white"` |
| Raw input | EDF or Neuralynx | Neuralynx (`LFPx{N}.ncs`, `_0000.ncs` splits) |
| Electrode discovery | labels file | `_KN.xlsx` / `_fsparc*.csv` / `*Connection*Table*.csv` via `iowa_utils` |

The site string is **`"UI"`**, not `"Iowa"`. All `.ncs`/`.edf`/resource-fork globs ignore
macOS AppleDouble (`._*`) files so loads from external/exFAT drives don't crash.

## Hidden assumptions and invariants

1. **Pipeline stage order** is fixed: load → reference → artifacts → epoch → baseline →
   spectral. Reordering requires updating tests and docs.
2. **Channel naming** is lowercased after load, spaces stripped. Bipolar labels are
   `la1-la2` style. NLX names derive from the filename stem; `_0000` split suffixes stripped.
3. **Time units**: event/behavior times are **seconds**; `neural_time = beh_time * slope +
   offset`. Mixing ms and seconds is the most common user error.
4. **Neuralynx sampling rate**: `load_lfp` downsamples mixed-rate channels to `min(srs)`
   (matching `lfp_preprocess_utils.make_mne`); the stable path never hard-errors on this.
5. **Determinism**: `oscillation_utils` surrogates take an explicit `rng_seed` (default 42)
   and are reproducible; `statistics_utils` permutations are **not** seeded — set
   `np.random.seed` globally if you need reproducibility during debugging.
6. **Electrode contract**: `load_electrode_metadata` requires only `label`; MSSM `wm_ref`
   additionally requires `label, x, y, z, manual` (+ `gm` for WM/OOB), and correctly excludes
   bad channels case-insensitively. ROI analysis (`analysis_utils`) expects `NMM`, `BN246`,
   `YBA_1`, `collapsed_manual`, derived `salman_region`.
7. **Dependency gating**: optional heavy packages (`fooof`, `mne-connectivity`, `neurodsp`,
   `statsmodels`, `seaborn`) are imported only through `validation.ensure_dependency`, never
   at stable-layer module top level. `patsy` and `tqdm` are real `statistics_utils`
   dependencies declared in the `analysis`/`dev` extras (not just transitive).
8. **No electrode localization**: the package consumes existing electrode/anatomy tables;
   it does not localize electrodes.

## Repository layout

```
LFPAnalysis/            # package (17 modules including __init__.py; see module table above)
LFPAnalysisBook/        # Jupyter Book (MyST v2, myst.yml) — canonical user docs
├── 00–16_*.md          # beginner + intermediate track
├── 20–25_*.md          # migration-from-old-repo track
├── smoke-tests/        # 8 deterministic CI notebooks (nbmake)
└── worked-examples/    # chapter-aligned tutorial notebooks
tests/                  # pytest suite + tests/data/ (synthetic fixtures preferred)
data/                   # sample FIF/CSV/XLSX for docs & notebook smoke tests only
scripts/                # non-canonical contributor notebooks + unmaintained/ (historical)
docs/                   # this file (contributor/agent context)
.cursor/skills/scaffold-analysis/  # versioned Cursor skill for scaffolding user notebooks
noxfile.py, pyproject.toml, pytest.ini, conftest.py, TESTING.md
```

## Tooling, tests, CI

- **Ruff**: line length 100, rules `E,F,I,W`, ignore `E501`; excludes `scripts/unmaintained`
  and `_build` directories (unmaintained notebooks / doc build output).
- **Nox sessions**: `lint` (`ruff check .` + `ruff format --check .`); `tests` (pytest
  excluding `notebook`/`slow`, coverage on `workflow`, `prep`, `builders`, `mne_compat`,
  `--cov-fail-under=80`); `docs` (`jupyter-book build --html --ci`); `notebooks` (nbmake on
  smoke-tests + mapped worked examples). See [`TESTING.md`](../TESTING.md).
- **Pytest markers**: `unit`, `integration`, `notebook`, `slow`, `optional_dep`
  (`pytest.ini`). `conftest.py` preloads NumPy before pytest-cov starts tracing.
- **CI** (`.github/workflows/ci.yml`): `lint`, `tests` (matrix 3.10–3.12), `macos-smoke`,
  `docs`, `notebooks`.
- **Docs tests**: `tests/test_docs_content.py` validates the chapter ↔ notebook map
  (`LFPAnalysisBook/notebook_map.yml`), `myst.yml` structure, and real API contracts
  (required symbols actually used in worked notebooks) rather than locking exact prose
  headings.

## Common pitfalls

- Importing a utility module directly before trying the stable API (`build_*_pipeline_config`
  + `run_pipeline`) — leads to wrong assumptions about defaults (e.g. explicit `slope`/
  `offset` are required by `lfp_preprocess_utils.make_epochs`, unlike `EpochConfig`'s
  `events_in_neural_time=True` shortcut).
- Using `laplacian` reference — not registered, raises `ConfigurationError`.
- Running FOOOF on continuous `Raw` via the stable API — requires `Epochs`.
- Behavioral times in milliseconds instead of seconds.
- Installing the base package and expecting `fooof`/`mne-connectivity` — install
  `.[analysis]` or `.[dev]`.
- Treating `scripts/` as canonical documentation — `LFPAnalysisBook/` is canonical;
  `scripts/unmaintained/` is historical reference only.

## Quick entry-point reference

| Goal | Entry point |
|------|-------------|
| Load sample data | `build_basic_pipeline_config` + `run_pipeline` |
| Event-locked analysis | `build_event_locked_pipeline_config` + `run_pipeline` |
| PSD / FOOOF | `build_spectral_pipeline_config` + `run_pipeline` |
| Old notebook code | import the utility module directly (e.g. `lfp_preprocess_utils`) + migration chapters 20–25 |
| TFR / connectivity | utility modules after stable preprocessing; book chapter 11 |
| ROI-based channel selection | `analysis_utils.select_picks_rois`, `select_rois_picks` |
| Behavioral synchronization | `sync_utils.synchronize_data` |
| Time-resolved statistics | `statistics_utils.time_resolved_mlm` |

## Scaffolding user analysis notebooks

When a user brings their own dataset and wants analysis notebooks (TFR, band power,
regressions, PSD/FOOOF, connectivity), use
[`.cursor/skills/scaffold-analysis/`](../.cursor/skills/scaffold-analysis/SKILL.md): it
interviews the user, then writes hybrid notebooks under `notebooks/<slug>/` (gitignored)
using the stable API and real `LFPAnalysisBook` chapters/worked-examples as its recipe
source. Never overwrite book notebooks; generated work stays out of version control.
