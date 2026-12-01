"""Tests for generic bad-channel / canonical-channel reference APIs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from LFPAnalysis.builders import build_basic_pipeline_config
from LFPAnalysis.config import ReferenceConfig
from LFPAnalysis.workflow import (
    preprocess_lfp,
    resolve_reference_bad_channels,
    resolve_reference_canonical_channels,
)


@pytest.mark.unit
def test_build_basic_pipeline_config_uses_explicit_bad_and_canonical_paths(tmp_path, mne_module):
    bads_fif = tmp_path / "legacy_bads.fif"
    reref_table = tmp_path / "Day1_reref_elec_df"
    raw = mne_module.io.RawArray(
        [[0.0, 1.0]],
        mne_module.create_info(["a1"], 100.0, ch_types=["seeg"]),
        verbose=False,
    )
    raw.info["bads"] = ["a1"]
    raw.save(bads_fif, overwrite=True)
    pd.DataFrame({"label": ["a1-a2"]}).to_csv(reref_table, index=False)

    load_path = tmp_path / "lfp_data.fif"
    raw.copy().save(load_path, overwrite=True)

    config = build_basic_pipeline_config(
        load_path,
        reference_method="bipolar",
        electrode_path=tmp_path / "labels.xlsx",
        bad_channels_path=bads_fif,
        canonical_channels_path=reref_table,
    )
    assert config.reference.bad_channels_path == bads_fif
    assert resolve_reference_bad_channels(config.reference) == ["a1"]
    assert config.reference.canonical_channels_path == reref_table
    assert resolve_reference_canonical_channels(config.reference) == ["a1-a2"]


@pytest.mark.unit
def test_preprocess_applies_bad_channels_path_before_bipolar(
    tmp_path, mne_module, monkeypatch
):
    bads_fif = tmp_path / "legacy_bads.fif"
    data_fif = tmp_path / "data.fif"
    elec = tmp_path / "elec.xlsx"
    elec.touch()

    raw = mne_module.io.RawArray(
        [[0.0, 1.0], [2.0, 3.0]],
        mne_module.create_info(["a1", "a2"], 100.0, ch_types=["seeg", "seeg"]),
        verbose=False,
    )
    raw.info["bads"] = ["a2"]
    raw.save(bads_fif, overwrite=True)

    raw_data = raw.copy()
    raw_data.info["bads"] = []
    raw_data.save(data_fif, overwrite=True)

    captured: dict[str, list[str]] = {}

    def _fake_ref_mne(*args, mne_data=None, elec_path=None, method=None, site=None, **kwargs):
        if mne_data is None and args:
            mne_data = args[0]
        captured["bads"] = list(mne_data.info["bads"])
        out = mne_data.copy().pick(["a1"])
        out.rename_channels({"a1": "a1-a2"})
        return out

    monkeypatch.setattr("LFPAnalysis.workflow.lfp_preprocess_utils.ref_mne", _fake_ref_mne)

    loaded = mne_module.io.read_raw_fif(data_fif, preload=True, verbose=False)
    config = ReferenceConfig(
        method="bipolar",
        electrode_path=elec,
        bad_channels_path=bads_fif,
    )
    preprocess_lfp(loaded, config)
    assert captured["bads"] == ["a2"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "subject,site",
    [
        ("MS026", "MSSM"),
        ("UI001", "UI"),
        ("UI002", "UI"),
        ("UI006", "UI"),
        ("UI007", "UI"),
    ],
)
def test_bipolar_montage_matches_legacy_reref_with_ephys_bads(subject, site):
    """EMU Day2 fif + Day1 bad annotations should reproduce Day1_reref_elec_df."""
    pytest.importorskip("pandas")
    pytest.importorskip("mne")

    emu_base = Path("/Volumes/T7 Shield/projects/guLab/Salman/EMU")
    ephys_base = Path("/Volumes/T7 Shield/projects/guLab/Salman/EphysAnalyses")
    load_path = emu_base / subject / "neural" / "Day2" / "lfp_data.fif"
    gt_path = ephys_base / subject / "Day1_reref_elec_df"
    bads_path = ephys_base / subject / "neural" / "Day1" / "raw_ieeg.fif"

    if not all(path.exists() for path in (load_path, gt_path, bads_path)):
        pytest.skip("EMU/EphysAnalyses fixtures not mounted")

    import pandas as pd
    from LFPAnalysis import build_basic_pipeline_config, run_pipeline

    gt_labels = pd.read_csv(gt_path)["label"].astype(str).tolist()

    if site == "MSSM":
        anat = emu_base / subject / "anat"
        electrode_path = anat / f"{subject}_labels.xlsx"
        if not electrode_path.exists():
            electrode_path = anat / f"{subject}_labels.csv"
        config = build_basic_pipeline_config(
            load_path,
            file_format="mne",
            reference_method="bipolar",
            electrode_path=electrode_path,
            bad_channels_path=bads_path,
            canonical_channels_path=gt_path,
            preload=True,
        )
    else:
        anat = emu_base / subject / "anat"
        kn = sorted(anat.glob(f"*{subject}*_KN.xlsx")) or sorted(anat.glob("*_KN.xlsx"))
        if not kn:
            pytest.skip(f"No KN localization for {subject}")
        config = build_basic_pipeline_config(
            load_path,
            file_format="mne",
            reference_method="bipolar",
            electrode_path=kn[0],
            electrode_site="UI",
            bad_channels_path=bads_path,
            canonical_channels_path=gt_path,
            preload=True,
        )

    assert config.reference.bad_channels_path == bads_path
    assert config.reference.canonical_channels_path == gt_path
    result = run_pipeline(config)
    assert list(result.referenced.ch_names) == gt_labels
    assert list(result.electrode_df["label"]) == gt_labels
