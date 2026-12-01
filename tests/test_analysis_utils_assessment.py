import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd


def _import_analysis_utils(monkeypatch):
    sys.modules.pop("LFPAnalysis.analysis_utils", None)

    mne_stub = types.ModuleType("mne")
    fooof_stub = types.ModuleType("fooof")
    fooof_stub.FOOOFGroup = type("DummyFOOOFGroup", (), {})
    pycatch22_stub = types.ModuleType("pycatch22")

    monkeypatch.setitem(sys.modules, "mne", mne_stub)
    monkeypatch.setitem(sys.modules, "fooof", fooof_stub)
    monkeypatch.setitem(sys.modules, "pycatch22", pycatch22_stub)

    return importlib.import_module("LFPAnalysis.analysis_utils")


def test_select_rois_picks_caches_yba_lookup(monkeypatch):
    analysis_utils = _import_analysis_utils(monkeypatch)
    analysis_utils._load_yba_roi_labels.cache_clear()

    read_calls = []

    def fake_read_excel(path):
        read_calls.append(path)
        return pd.DataFrame(
            {
                "Long.name": ["hippocampus"],
                "Custom": ["HPC"],
            }
        )

    monkeypatch.setattr(
        analysis_utils,
        "_yba_roi_excel_path",
        lambda: Path("/tmp") / "YBA_ROI_labelled.xlsx",
    )
    monkeypatch.setattr(analysis_utils.pd, "read_excel", fake_read_excel)

    elec_data = pd.DataFrame(
        {
            "label": ["chan1"],
            "NMM": ["hippocampus"],
            "BN246": ["hippocampus"],
            "YBA_1": ["hippocampus"],
            "collapsed_manual": [np.nan],
        }
    )

    assert analysis_utils.select_rois_picks(elec_data, "chan1") == "HPC"
    assert analysis_utils.select_rois_picks(elec_data, "chan1") == "HPC"
    assert len(read_calls) == 1


def test_select_rois_picks_preserves_ec_even_without_manual_label(monkeypatch):
    """Regression test: NMM-assigned entorhinal cortex ('EC') must survive
    the YBA lookup below it. Previously, whenever `manual_label` was NaN,
    the YBA lookup unconditionally overwrote `roi` -- even if it had already
    been set to 'EC' -- as long as the electrode's YBA_1 label happened to
    match some (unrelated) row in the lookup table."""
    analysis_utils = _import_analysis_utils(monkeypatch)
    analysis_utils._load_yba_roi_labels.cache_clear()

    monkeypatch.setattr(
        analysis_utils,
        "_yba_roi_excel_path",
        lambda: Path("/tmp") / "YBA_ROI_labelled.xlsx",
    )
    monkeypatch.setattr(
        analysis_utils.pd,
        "read_excel",
        lambda path: pd.DataFrame({"Long.name": ["hippocampus"], "Custom": ["HPC"]}),
    )

    elec_data = pd.DataFrame(
        {
            "label": ["chan1"],
            "NMM": ["entorhinal cortex"],
            "BN246": ["hippocampus"],
            # YBA_1 coincidentally matches a (unrelated) row in the lookup
            # table below, which used to clobber the 'EC' assignment.
            "YBA_1": ["hippocampus"],
            "collapsed_manual": [np.nan],
        }
    )

    assert analysis_utils.select_rois_picks(elec_data, "chan1") == "EC"
    analysis_utils._load_yba_roi_labels.cache_clear()


def test_select_rois_picks_manual_label_takes_precedence_over_yba(monkeypatch):
    """Regression test: a present `manual_label` must take precedence over
    the automated YBA lookup, not only when YBA_1 says 'unknown'. Previously
    the manual label was silently ignored whenever YBA_1 held *any* other
    (non-'unknown') value, even an unrelated/wrong one."""
    analysis_utils = _import_analysis_utils(monkeypatch)
    analysis_utils._load_yba_roi_labels.cache_clear()

    monkeypatch.setattr(
        analysis_utils,
        "_yba_roi_excel_path",
        lambda: Path("/tmp") / "YBA_ROI_labelled.xlsx",
    )
    monkeypatch.setattr(
        analysis_utils.pd,
        "read_excel",
        lambda path: pd.DataFrame(
            {"Long.name": ["manuallabeledregion"], "Custom": ["dlPFC"]}
        ),
    )

    elec_data = pd.DataFrame(
        {
            "label": ["chan1"],
            "NMM": ["unrelated"],
            "BN246": ["unrelated"],
            # YBA_1 is present (not "unknown") but does not correspond to a
            # row in the lookup table, and the manual label should win
            # regardless.
            "YBA_1": ["amygdala"],
            "collapsed_manual": ["manuallabeledregion"],
        }
    )

    assert analysis_utils.select_rois_picks(elec_data, "chan1") == "dlPFC"
    analysis_utils._load_yba_roi_labels.cache_clear()


def test_select_picks_rois_does_not_mutate_caller_list(monkeypatch):
    """Regression test: passing a list of ROI names must not mutate the
    caller's list via the internal `.remove()`/`+=` grouping logic."""
    analysis_utils = _import_analysis_utils(monkeypatch)

    elec_data = pd.DataFrame(
        {
            "label": ["c1", "c2", "c3"],
            "YBA_1": ["region_a", "region_b", "cingulate gyrus a"],
        }
    )

    roi_list = ["anterior_cingulate"]
    roi_list_copy = list(roi_list)

    analysis_utils.select_picks_rois(elec_data, roi_list)

    assert roi_list == roi_list_copy


def test_lfp_sta_sem_uses_trial_count_and_skips_boundary_events(monkeypatch):
    """Regression test for two bugs in `lfp_sta`:

    1. SEM denominator must be sqrt(n_trials), not sqrt(n_timepoints).
    2. Events whose pre/post window falls outside the signal must be
       excluded from the mean/SEM (previously they were zero-filled and
       silently averaged in as spurious 0s).
    """
    analysis_utils = _import_analysis_utils(monkeypatch)

    sr = 10.0
    pre = 1.0
    post = 1.0
    signal = np.arange(100, dtype=float)

    # Two events comfortably inside the signal, plus one event near the very
    # start whose window (idx1 = 5 - 10 = -5) falls outside the signal and
    # must be skipped.
    ev_times = np.array([0.5, 5.0, 6.0])

    sta, ste = analysis_utils.lfp_sta(ev_times, signal, sr, pre, post)

    window_len = int(pre * sr) + int(post * sr)
    expected_sta = 45.0 + np.arange(window_len)  # mean of samples 40:60 and 50:70
    expected_ste = 5.0 / np.sqrt(2)  # std of the two valid trials / sqrt(n_valid=2)

    np.testing.assert_allclose(sta, expected_sta)
    np.testing.assert_allclose(ste, np.full(window_len, expected_ste))
