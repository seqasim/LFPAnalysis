# LFPAnalysis

LFPAnalysis is a Python toolkit for turning human intracranial and local field potential recordings into MNE-native objects, preprocessing them reproducibly, synchronizing them with behavioral data, and running downstream analyses such as referencing, baselining, PSD/FOOOF, time-frequency analysis, connectivity, and statistics.

## Who this is for

- total beginners who want a guided path from a sample file to an interpretable result
- existing users of the old notebooks who need a concrete migration path
- advanced users who still want direct access to the underlying utility modules

## Public interface choices

### Stable beginner-facing API

Use this first.

```python
from pathlib import Path
from LFPAnalysis import build_basic_pipeline_config, run_pipeline

config = build_basic_pipeline_config(Path("data/sample_ieeg.fif"), file_format="mne")
result = run_pipeline(config)
```

### Direct utility modules for old notebook users

Use `lfp_preprocess_utils`, `analysis_utils`, and `oscillation_utils` directly when translating old code incrementally or when the stable API does not yet cover your workflow, especially for time-frequency and connectivity analyses.

```python
from LFPAnalysis import lfp_preprocess_utils

epochs = lfp_preprocess_utils.make_epochs(
    load_path="data/sample_ieeg_continuous_rest.fif",
    slope=1.0,
    offset=0.0,  # demo times are already neural seconds; identity sync transform
    behav_name="demo",
    behav_times=[5.0, 10.0, 15.0],
    ev_start_s=0.5,
    ev_end_s=1.0,
)
```

The advanced utility layer now shares a few explicit conventions:

- Iowa and Neuralynx channel helpers normalize channel names to lowercase `lfpx...` labels before downstream matching.
- Neuralynx parsers emit warnings for skipped or empty channels instead of printing progress noise during library calls.
- Baseline helpers in `lfp_preprocess_utils` use NumPy broadcasting, so their outputs feed directly into surrogate and statistics helpers without manual reshaping.
- Surrogate helpers in `oscillation_utils` remain deterministic when you pass `rng_seed`.

If you need to combine utility modules directly, use the advanced utility interoperability chapter in `LFPAnalysisBook/11_advanced_utility_interoperability.md`.

## Which entry point should I use?

- I just want to load sample data: `build_basic_pipeline_config(...)`
- I want to epoch task events: `build_event_locked_pipeline_config(...)`
- I want PSD or FOOOF: `build_spectral_pipeline_config(...)`
- I used the old notebooks: import `lfp_preprocess_utils` directly, plus the migration chapters in `LFPAnalysisBook/`

## Install

### Recommended: conda

```bash
git clone https://github.com/seqasim/LFPAnalysis.git
cd LFPAnalysis
conda env create -f environment.yml      # this already runs `pip install -e .`
conda activate LFPAnalysis
python -m ipykernel install --user --name LFPAnalysis --display-name "LFPAnalysis"
```

Verify the install from a neutral directory (not the repo root), so a broken or cwd-masked install fails loudly:

```bash
cd ~
python -c "import sys, LFPAnalysis; print(sys.executable); print(LFPAnalysis.__file__)"
```

In Jupyter or VS Code, select the **LFPAnalysis** kernel before running any notebook.

### Alternative: pip / venv

```bash
git clone https://github.com/seqasim/LFPAnalysis.git
cd LFPAnalysis
pip install -e .[dev]          # contributor path
# or: pip install -e .[analysis]
```

## Beginner quickstart

```python
from pathlib import Path
from LFPAnalysis import build_event_locked_pipeline_config, run_pipeline

config = build_event_locked_pipeline_config(
    Path("data/sample_ieeg_continuous_rest.fif"),
    file_format="mne",
    event_name="demo",
    event_times=[5.0, 10.0, 15.0],
    events_in_neural_time=True,  # demo times are already neural seconds
    baseline_mode="zscore",
    baseline_window=(-0.5, 0.0),
)
result = run_pipeline(config)
print(result.epochs)
print(result.baseline_summary.head())
```

## Documentation tracks

The canonical onboarding path is `LFPAnalysisBook/`.

- Beginner Track: first load, first reference, first artifact pass, first baseline, first event-locked workflow, first PSD/TFR/connectivity workflow
- Advanced Utility Interoperability: how `iowa_utils`, `nlx_utils`, `sync_utils`, `lfp_preprocess_utils`, `analysis_utils`, `oscillation_utils`, and `statistics_utils` fit together
- Coming From The Old Repo: side-by-side translations for the condensed notebook, TFR, and connectivity workflows

## What is stable vs transitional

### Stable

- typed config dataclasses
- convenience builders
- `run_pipeline`
- standardized artifact and baseline outputs

### Transitional

- migration documentation for old notebook users translating directly to utility-module calls

### Still advanced

- most time-frequency orchestration
- most connectivity orchestration
- reserved stable entries such as `laplacian`

## Testing

```bash
nox -s tests
nox -s docs
nox -s notebooks
```

## Contributing and citation

- Contribution guide: `CONTRIBUTING.md`
- Security policy: `SECURITY.md`
- Citation metadata: `CITATION.cff`
- Changelog: `CHANGELOG.md`
