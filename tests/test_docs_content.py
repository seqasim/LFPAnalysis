"""Content checks for the beginner and migration documentation tracks.

These tests favor "real contracts" (files exist, symbols used in notebooks are real,
no reference to modules that were actually deleted) over locking exact AI-generated
prose headings. A few lightweight structural checks remain where they catch genuine
regressions (e.g. migration chapters actually showing old-vs-new code).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "LFPAnalysisBook"
ADVANCED_UTILITY_CHAPTER = BOOK / "11_advanced_utility_interoperability.md"
NOTEBOOK_MAP = yaml.safe_load((BOOK / "notebook_map.yml").read_text())
MYST = yaml.safe_load((BOOK / "myst.yml").read_text())

BEGINNER_CHAPTERS = [
    BOOK / "03_first_load.md",
    BOOK / "04_first_reference.md",
    BOOK / "05_first_artifact_pass.md",
    BOOK / "07_first_event_locked_workflow.md",
    BOOK / "08_first_psd_and_fooof.md",
    BOOK / "09_first_time_frequency.md",
    BOOK / "10_first_connectivity_and_surrogates.md",
]
MIGRATION_CHAPTERS = [
    BOOK / "20_old_repo_mental_model.md",
    BOOK / "21_legacy_function_mapping.md",
    BOOK / "22_translate_condensed_notebook.md",
    BOOK / "23_translate_tfr_workflow.md",
    BOOK / "24_translate_connectivity_workflow.md",
    BOOK / "25_legacy_only_surfaces.md",
]
ALL_CHAPTER_MARKDOWN = sorted(BOOK.glob("*.md"))

PLOT_MARKERS = ("plt.", "imshow", "semilogy", "hist(", ".plot(", "axvspan", "colorbar")
DEBUG_PATTERNS = (
    "agent log",
    "debug-",
    "/Users/",
    "C:\\Users\\",
)
# Modules/wrapper layers that were deleted during the refactor. Docs should never
# reference these again; direct utility-module imports replace them.
REMOVED_MODULE_REFERENCES = (
    "LFPAnalysis.legacy",
    "LFPAnalysis.advanced",
    "LFPAnalysis._scratch_utils",
    "from .legacy",
    "from .advanced",
)


def _notebook_cells(path: Path) -> list[dict]:
    return json.loads(path.read_text())["cells"]


def _notebook_source(path: Path) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in _notebook_cells(path))


def _notebook_markdown(path: Path) -> str:
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in _notebook_cells(path)
        if cell["cell_type"] == "markdown"
    )


def _notebook_code(path: Path) -> str:
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in _notebook_cells(path)
        if cell["cell_type"] == "code"
    )


def _toc_file_entries(toc: list[dict]) -> list[str]:
    """Flatten myst.yml's project.toc (with nested `children`) into file paths."""
    files: list[str] = []
    for entry in toc:
        if "file" in entry:
            files.append(entry["file"])
        for child in entry.get("children", []):
            if "file" in child:
                files.append(child["file"])
    return files


@pytest.mark.unit
def test_myst_toc_entries_all_exist():
    """Every file referenced in myst.yml's table of contents must exist on disk."""
    files = _toc_file_entries(MYST["project"]["toc"])
    assert files, "myst.yml project.toc is empty"
    missing = [f for f in files if not (BOOK / f).exists()]
    assert not missing, f"myst.yml references missing files: {missing}"


@pytest.mark.unit
def test_toc_lists_every_mapped_worked_example():
    """Every worked-example notebook in notebook_map.yml must appear in myst.yml's toc."""
    toc_files = set(_toc_file_entries(MYST["project"]["toc"]))
    for entry in NOTEBOOK_MAP["worked_examples"]:
        assert entry["notebook"] in toc_files, (
            f"myst.yml toc missing worked example {entry['notebook']}"
        )


@pytest.mark.unit
def test_every_markdown_chapter_is_in_myst_toc_or_intentionally_excluded():
    """Every chapter .md file should be reachable from myst.yml, except intro.md (the root doc)."""
    toc_files = set(_toc_file_entries(MYST["project"]["toc"]))
    for path in ALL_CHAPTER_MARKDOWN:
        rel = path.relative_to(BOOK).as_posix()
        if rel == "intro.md":
            continue
        assert rel in toc_files, f"{rel} exists but is not referenced in myst.yml toc"


@pytest.mark.unit
def test_no_docs_reference_removed_modules():
    """Book chapters must not reference legacy.py/advanced/_scratch_utils (deleted modules)."""
    for path in ALL_CHAPTER_MARKDOWN:
        text = path.read_text()
        for pattern in REMOVED_MODULE_REFERENCES:
            assert pattern not in text, f"{path.name} references removed module: {pattern!r}"


@pytest.mark.unit
def test_worked_notebooks_do_not_reference_removed_modules():
    for entry in NOTEBOOK_MAP["worked_examples"]:
        source = _notebook_source(BOOK / entry["notebook"])
        for pattern in REMOVED_MODULE_REFERENCES:
            assert pattern not in source, f"{entry['notebook']} references removed module: {pattern!r}"


@pytest.mark.unit
def test_beginner_chapters_have_next_step_pointer():
    """Light structural check: every beginner chapter should route the reader forward."""
    for path in BEGINNER_CHAPTERS:
        text = path.read_text()
        assert "Next step:" in text, f"{path.name} is missing a 'Next step:' pointer"


@pytest.mark.unit
def test_migration_chapters_include_old_and_new_code_examples():
    """Real contract: migration chapters must actually show both old and new code."""
    for path in MIGRATION_CHAPTERS:
        text = path.read_text()
        assert "### Old workflow" in text
        assert "### New workflow" in text
        assert text.count("```python") >= 2


@pytest.mark.unit
def test_interface_guide_names_real_public_surfaces():
    text = (BOOK / "00_interface_guide.md").read_text()
    assert "11_advanced_utility_interoperability" in text
    assert "build_analysis_config" in text
    assert "build_spectral_pipeline_config" in text
    for pattern in REMOVED_MODULE_REFERENCES:
        assert pattern not in text, f"00_interface_guide.md references removed module: {pattern!r}"


@pytest.mark.unit
def test_advanced_utility_chapter_names_the_shared_module_stack():
    text = ADVANCED_UTILITY_CHAPTER.read_text()
    for module_name in [
        "iowa_utils",
        "nlx_utils",
        "sync_utils",
        "lfp_preprocess_utils",
        "analysis_utils",
        "oscillation_utils",
        "statistics_utils",
    ]:
        assert module_name in text
    assert "## Shared conventions after cleanup" in text


@pytest.mark.unit
def test_notebook_map_files_exist_and_have_goal_next_step():
    for entry in NOTEBOOK_MAP["worked_examples"]:
        chapter = BOOK / entry["chapter"]
        notebook = BOOK / entry["notebook"]
        assert chapter.exists(), f"missing chapter {chapter.name}"
        assert notebook.exists(), f"missing notebook for {chapter.name}: {notebook}"
        markdown = _notebook_markdown(notebook)
        assert "## Goal" in markdown, f"{notebook.name} missing ## Goal"
        assert "## Next step" in markdown or "## Next Step" in markdown, f"{notebook.name} missing Next step"


@pytest.mark.unit
def test_worked_notebooks_use_notebook_relative_data_paths():
    prefix = NOTEBOOK_MAP["api_contracts"]["notebook_data_prefix"]
    for entry in NOTEBOOK_MAP["worked_examples"]:
        code = _notebook_code(BOOK / entry["notebook"])
        if "data/" not in code and "sample_" not in code:
            continue
        bad = re.findall(r"""Path\(['\"](\.\./data/[^'\"]+)['\"]\)""", code)
        for path in bad:
            assert path.startswith(prefix), f"{entry['notebook']} uses {path}; expected {prefix}..."


@pytest.mark.unit
def test_chapter_code_blocks_use_chapter_relative_data_paths():
    prefix = NOTEBOOK_MAP["api_contracts"]["chapter_data_prefix"]
    for path in BEGINNER_CHAPTERS:
        text = path.read_text()
        bad = re.findall(r"""Path\(['\"](\.\./\.\./data/[^'\"]+)['\"]\)""", text)
        assert not bad, f"{path.name} uses notebook-depth paths in prose: {bad}"
        hits = re.findall(r"""Path\(['\"](\.\./data/[^'\"]+)['\"]\)""", text)
        for hit in hits:
            assert hit.startswith(prefix)


@pytest.mark.unit
def test_worked_notebooks_contain_required_symbols_and_plots():
    for entry in NOTEBOOK_MAP["worked_examples"]:
        source = _notebook_source(BOOK / entry["notebook"])
        for symbol in entry.get("required_symbols", []):
            assert symbol in source, f"{entry['notebook']} missing required symbol {symbol}"
        if entry.get("required_plot"):
            assert any(marker in source for marker in PLOT_MARKERS), (
                f"{entry['notebook']} promised a plot but has no plotting markers"
            )


@pytest.mark.unit
def test_worked_notebooks_have_no_debug_or_absolute_user_paths():
    for entry in NOTEBOOK_MAP["worked_examples"]:
        source = _notebook_source(BOOK / entry["notebook"])
        for pattern in DEBUG_PATTERNS:
            assert pattern not in source, f"{entry['notebook']} contains forbidden pattern {pattern!r}"


@pytest.mark.unit
def test_worked_notebooks_reference_advanced_utility_when_needed():
    notebook_paths = [
        BOOK / "worked-examples" / "08_first_psd_and_fooof_run.ipynb",
        BOOK / "worked-examples" / "10_first_connectivity_run.ipynb",
        BOOK / "worked-examples" / "22_migrating_condensed_notebook.ipynb",
    ]
    for path in notebook_paths:
        markdown = _notebook_markdown(path)
        assert "11_advanced_utility_interoperability" in markdown


@pytest.mark.unit
def test_event_locked_chapter_documents_same_and_cross_event_baseline():
    text = (BOOK / "07_first_event_locked_workflow.md").read_text()
    assert "build_event_locked_pipeline_config" in text
    assert "run_pipeline" in text
    assert "baseline_mode" in text
    assert "baseline_start" in text
    assert "baseline_event_times" in text
    assert "cross-event" in text.lower()


@pytest.mark.unit
def test_saving_chapter_lists_full_pipeline_result_fields():
    text = (BOOK / "15_saving_and_organizing_results.md").read_text()
    for field_name in ("tfr", "electrode_df", "sync"):
        assert field_name in text, f"15_saving_and_organizing_results.md missing {field_name}"
