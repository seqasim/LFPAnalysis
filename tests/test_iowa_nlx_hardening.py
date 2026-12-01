"""Regression tests for Iowa / Neuralynx clinical edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.mark.unit
def test_parse_header_skips_malformed_lines_and_continues():
    from LFPAnalysis import nlx_utils

    raw = (
        "######## Neuralynx Data File Header\r\n"
        "-FileName test.ncs\r\n"
        "## Time Opened (m/d/y): 1/1/2020  At time: 12:00:00.0\r\n"
        "## Time Closed (m/d/y): 1/1/2020  At time: 12:01:00.0\r\n"
        "-SamplingFrequency 2000\r\n"
        "this line is malformed without a dash value\r\n"
        "-ADBitVolts 0.0000001\r\n"
    ).encode("iso-8859-1")
    hdr = nlx_utils.parse_header(raw)
    assert hdr["SamplingFrequency"] == "2000"
    assert hdr["ADBitVolts"] == "0.0000001"


@pytest.mark.unit
def test_iowa_connect_table_strips_nbsp(tmp_path):
    from LFPAnalysis import iowa_utils

    path = tmp_path / "Connection Table.csv"
    path.write_text(
        "Code,Contact Location,NLX-LFPx channel\n"
        "DEPTH,\xa0Left Hippocampus,1:2\n"
        "UNUSED,Unused,3\n"
        "scalp,Scalp,4\n"
    )
    eeg, resp, ekg, seeg, drop = iowa_utils.extract_names_connect_table(str(path))
    assert seeg == ["lfpx1", "lfpx2"]
    assert drop == ["lfpx3"]
    assert eeg == ["lfpx4"]


@pytest.mark.unit
def test_wm_ref_ui_excludes_bad_lfpx_channels(tmp_path, mne_module):
    from LFPAnalysis.lfp_preprocess_utils import wm_ref

    # Need >=4 usable WM contacts after excluding bads (argpartition kth=3).
    channels = list(range(1, 8))
    labels = [f"lfpx{ch}" for ch in channels]
    regions = [
        "Left-Cerebral-White-Matter",
        "Left-Cerebral-White-Matter",
        "Left-Cerebral-White-Matter",
        "Left-Cerebral-White-Matter",
        "Left-Cerebral-White-Matter",
        "ctx-lh-hippocampus",
        "ctx-lh-amygdala",
    ]
    elec = pd.DataFrame(
        {
            "Channel": channels,
            "label": labels,
            "DesikanKilliany": regions,
            "mni_x": np.arange(len(channels), dtype=float),
            "mni_y": np.arange(len(channels), dtype=float),
            "mni_z": np.arange(len(channels), dtype=float),
        }
    )
    path = tmp_path / "elec.csv"
    elec.to_csv(path, index=False)

    raw = mne_module.io.RawArray(
        np.random.randn(len(channels), 500).astype(np.float32),
        mne_module.create_info(labels, 100.0, ch_types="seeg"),
        verbose=False,
    )
    raw.info["bads"] = ["lfpx1"]  # white-matter contact marked bad

    anode, cathode, drop_wm, oob = wm_ref(
        mne_data=raw,
        elec_path=str(path),
        bad_channels=raw.info["bads"],
        unmatched_seeg=[],
        site="UI",
    )
    # lfpx1 is bad WM and must not be used as a cathode.
    assert "lfpx1" not in [c.lower() for c in cathode]
    assert len(anode) >= 1


@pytest.mark.unit
def test_discover_ncs_ignores_appledouble(tmp_path, monkeypatch):
    from LFPAnalysis import workflow

    real = tmp_path / "LFPx1.ncs"
    apple = tmp_path / "._LFPx1.ncs"
    real.write_bytes(b"dummy")
    apple.write_bytes(b"dummy")

    monkeypatch.setattr(
        "LFPAnalysis.nlx_utils.load_ncs",
        lambda path: {"data": np.zeros(10), "sampling_rate": 1000},
    )
    found = workflow._discover_ncs_files(tmp_path)
    assert found == [real]


@pytest.mark.unit
def test_load_lfp_mixed_sr_downsamples(tmp_path, mne_module, monkeypatch):
    from LFPAnalysis.config import LoadConfig
    from LFPAnalysis.workflow import load_lfp

    (tmp_path / "a.ncs").write_bytes(b"x")
    (tmp_path / "b.ncs").write_bytes(b"x")

    def _fake_parse(files, **kwargs):
        return (
            [np.ones(1000, dtype=np.float32), np.ones(2000, dtype=np.float32)],
            [1000.0, 2000.0],
            ["ch1", "ch2"],
            ["seeg", "seeg"],
        )

    monkeypatch.setattr("LFPAnalysis.nlx_utils.parse_subject_nlx_data", _fake_parse)
    monkeypatch.setattr(
        "LFPAnalysis.nlx_utils.load_ncs",
        lambda path: {"data": np.zeros(10), "sampling_rate": 1000},
    )

    with pytest.warns(RuntimeWarning, match="mixed sampling rates"):
        raw = load_lfp(
            LoadConfig(
                path=tmp_path,
                file_format="neuralynx",
                preload=True,
                resample_sfreq=None,
                notch_freqs=None,
                seeg_names=["ch1", "ch2"],
            )
        )
    assert raw.info["sfreq"] == pytest.approx(1000.0)
    assert set(raw.ch_names) == {"ch1", "ch2"}
