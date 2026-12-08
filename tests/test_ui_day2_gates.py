"""Offline unit tests for Iowa Day 2 audit gates in scripts/rerun_ui_day2_and_verify.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "rerun_ui_day2_and_verify.py"
)


@pytest.fixture(scope="module")
def gates():
    spec = importlib.util.spec_from_file_location("rerun_ui_day2_and_verify", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses require the module to be registered before @dataclass runs.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# Irregular inter-pulse deltas (base→cue / cue→next-base), patterned after Iowa
# Day2 timing. Constant 0.8/4.2 alternation is too periodic for
# synchronize_data_robust at the default correlation threshold.
_PULSE_DELTAS = np.array(
    [
        0.8529549,
        9.3884893,
        0.8158129,
        4.8053177,
        0.8347681,
        6.5043442,
        0.6661105,
        5.1050899,
        0.8538643,
        4.3668073,
        0.7043672,
        7.2219041,
        0.8956412,
        3.9124508,
        0.5825137,
        8.1045520,
        0.9348729,
        5.6671204,
        0.7491023,
        6.0183345,
        0.8015790,
        4.5521907,
        0.9204415,
        9.0112286,
        0.6504922,
        5.8834410,
        1.0015790,
        3.7745521,
        0.7123348,
        7.9056612,
        0.8841998,
        4.1209983,
        0.7684401,
        6.3390024,
        0.9551027,
        5.4412290,
        0.6238814,
        8.5521903,
        0.8419585,
        4.9901126,
    ],
    dtype=float,
)


def _beh_frame(n: int = 8, *, nan_cue_at: int | None = None) -> pd.DataFrame:
    n_pulses = 2 * n
    deltas = np.tile(_PULSE_DELTAS, int(np.ceil((n_pulses - 1) / len(_PULSE_DELTAS))))[
        : n_pulses - 1
    ]
    pulses = np.concatenate([[10.0], 10.0 + np.cumsum(deltas)])
    base = pulses[0::2][:n]
    cue = pulses[1::2][:n]
    if nan_cue_at is not None:
        cue = cue.copy()
        cue[nan_cue_at] = np.nan
    return pd.DataFrame(
        {
            "participant": ["UI001"] * n,
            "test_day": ["Day2"] * n,
            "cue_on": cue,
            "baseline_start_mem": base,
            "reward": [1] * n,
            "rpe": np.linspace(-1, 1, n),
            "said_old": [True] * n,
            "correct": [True] * n,
            "item_status": ["old"] * n,
            "rt": [0.5] * n,
        }
    )


def _make_ttl_from_beh(beh: pd.DataFrame, slope: float = 1.00001, offset: float = 12.5):
    pulses = np.sort(
        np.concatenate(
            [
                beh["baseline_start_mem"].to_numpy(dtype=float),
                beh["cue_on"].to_numpy(dtype=float),
            ]
        )
    )
    # Extra unmatched end TTLs, as in real Iowa Day2 recordings.
    ttl = np.concatenate(
        [
            [offset - 20.0, offset - 5.0],
            pulses * slope + offset,
            [(pulses[-1] * slope + offset) + 8.0],
        ]
    )
    return ttl, slope, offset, pulses


@pytest.mark.unit
def test_gate_behavior_passes_and_rejects_nan(gates, tmp_path):
    beh = _beh_frame(10)
    beh_csv = tmp_path / "memory_df_UI001_Day2.csv"
    beh.to_csv(beh_csv, index=False)
    psy_dir = tmp_path / "psy"
    psy_dir.mkdir()
    # 3 header-like empty image rows + 10 real trials, matching PsychoPy shape.
    psy = pd.DataFrame(
        {
            "image.started": [np.nan, np.nan, np.nan] + list(range(10)),
        }
    )
    psy.to_csv(psy_dir / "trial.csv", index=False)

    out = gates.gate_behavior("UI001", beh_csv, psy_dir)
    assert len(out) == 10

    bad = _beh_frame(10, nan_cue_at=3)
    bad_csv = tmp_path / "bad.csv"
    bad.to_csv(bad_csv, index=False)
    with pytest.raises(gates.GateError, match="NaN"):
        gates.gate_behavior("UI001", bad_csv, psy_dir)


@pytest.mark.unit
def test_gate_sync_passes_clean_alignment(gates):
    beh = _beh_frame(20)
    ttl, slope_true, offset_true, _ = _make_ttl_from_beh(beh)
    sync = gates.gate_sync("UI001", beh, ttl)
    assert abs(sync.slope - slope_true) < 1e-4
    assert abs(sync.offset - offset_true) < 1e-2
    assert sync.r_value > 0.9999
    assert sync.max_residual_ms < 2.0
    assert len(set(sync.matched_ttl_indices.tolist())) == sync.n_beh_pulses


@pytest.mark.unit
def test_epoch_ttl_alignment_catches_zero_offset_regression(gates):
    """80 count-matched epochs cut with offset=0 must fail Gate F TTL alignment.

    This is the Sep-1 failure mode: epoch *count* matched behavior, but times
    were shifted by tens to hundreds of seconds.
    """
    beh = _beh_frame(20)
    ttl, slope, offset, _ = _make_ttl_from_beh(beh)
    sync = gates.SyncInfo(
        slope=slope,
        offset=offset,
        r_value=1.0,
        median_residual_ms=0.05,
        max_residual_ms=0.2,
        n_beh_pulses=40,
        n_ttl=len(ttl),
        matched_ttl_indices=np.arange(40),
    )

    sfreq = 500.0
    # Correct neural times (would pass).
    good_times = beh["cue_on"].to_numpy(dtype=float) * slope + offset
    # Wrong times: behavioral seconds treated as neural (offset ignored) — Sep-1 style.
    bad_times = beh["cue_on"].to_numpy(dtype=float)

    def _fake_epochs(event_times_s, tmin=-1.0, tmax=2.0):
        events = np.column_stack(
            [
                np.rint(event_times_s * sfreq).astype(int),
                np.zeros(len(event_times_s), dtype=int),
                np.ones(len(event_times_s), dtype=int),
            ]
        )
        n_times = int(round((tmax - tmin) * sfreq)) + 1
        data = np.zeros((len(event_times_s), 2, n_times), dtype=np.float64)

        class _Info(dict):
            pass

        info_obj = _Info({"sfreq": sfreq, "bads": []})

        meta = pd.DataFrame(
            {
                "trial_index": list(range(len(event_times_s))),
                "cue_on": beh["cue_on"].tolist(),
                "baseline_start_mem": beh["baseline_start_mem"].tolist(),
            }
        )

        class _FakeEpochs:
            def __init__(self):
                self.events = events
                self.info = info_obj
                self.tmin = tmin
                self.tmax = tmax
                self.metadata = meta
                self.drop_log = tuple(() for _ in event_times_s)
                self.ch_names = ["a-b", "c-d"]

            def __len__(self):
                return len(event_times_s)

            def get_data(self, copy=False):
                return data

        return _FakeEpochs()

    good_cue = _fake_epochs(good_times, -1.0, 2.0)
    good_base = _fake_epochs(
        beh["baseline_start_mem"].to_numpy(dtype=float) * slope + offset,
        -1.0,
        1.75,
    )
    # Should pass TTL alignment
    gates._assert_epoch_ttl_alignment("UI001", "cue_on", good_cue, ttl)

    bad_cue = _fake_epochs(bad_times, -1.0, 2.0)
    with pytest.raises(gates.GateError, match="Sep-1 misalignment"):
        gates._assert_epoch_ttl_alignment("UI001", "cue_on", bad_cue, ttl)

    # Full audit_epochs with wrong cue times should also fail
    with pytest.raises(gates.GateError, match="Sep-1 misalignment"):
        gates.audit_epochs(
            "UI001",
            beh,
            bad_cue,
            good_base,
            sync,
            ttl,
            flagged_pairs=[],
            require_bads_set=False,
        )


@pytest.mark.unit
def test_gate_clock_rejects_ncs_gap_and_duration_mismatch(gates, monkeypatch, tmp_path):
    day2 = tmp_path / "Day2"
    day2.mkdir()
    nev = day2 / "Events.nev"
    ncs = day2 / "LFPx1.ncs"
    fif = day2 / "lfp_data.fif"
    nev.write_bytes(b"x")
    ncs.write_bytes(b"x")
    fif.write_bytes(b"x")

    sfreq = 2000.0
    n_records = 20
    ts0 = 1_000_000.0  # seconds-scale fake absolute clock already in seconds after *1e-6
    # Build synthetic records with a gap mid-stream.
    timestamps_us = (np.arange(n_records) * (512 / sfreq) + ts0) * 1e6
    timestamps_us[10:] += 50_000  # +50 ms gap before record 10
    num_valid = np.full(n_records, 512, dtype=np.int32)
    num_valid[-1] = 100
    sample_freq = np.full(n_records, sfreq)
    records = np.zeros(
        n_records,
        dtype=[
            ("TimeStamp", np.uint64),
            ("SampleFreq", np.float64),
            ("NumValidSamples", np.int32),
        ],
    )
    records["TimeStamp"] = timestamps_us.astype(np.uint64)
    records["SampleFreq"] = sample_freq
    records["NumValidSamples"] = num_valid

    monkeypatch.setattr(gates, "_load_ncs_records", lambda path: records)

    # Gap should fail before FIF is even opened.
    with pytest.raises(gates.GateError, match="NCS timestamp gaps"):
        gates.gate_clock("UI001", day2, fif)

    # Contiguous timestamps but FIF duration mismatch.
    timestamps_us2 = (np.arange(n_records) * (512 / sfreq) + ts0) * 1e6
    records2 = records.copy()
    records2["TimeStamp"] = timestamps_us2.astype(np.uint64)
    monkeypatch.setattr(gates, "_load_ncs_records", lambda path: records2)

    class _FakeRaw:
        n_times = int(n_records * 512) + 50  # mismatch
        info = {"sfreq": 500.0}

        def __init__(self, *a, **k):
            pass

    import mne

    monkeypatch.setattr(mne.io, "read_raw_fif", lambda *a, **k: _FakeRaw())
    with pytest.raises(gates.GateError, match="fif duration"):
        gates.gate_clock("UI001", day2, fif)


@pytest.mark.unit
def test_flagged_day2_only_pairs(gates):
    canonical = [
        "lfpx1-lfpx2",
        "lfpx2-lfpx3",
        "lfpx10-lfpx11",
        "lfpx20-lfpx21",
    ]
    day1_bads = ["lfpx2", "lfpx99"]
    day2_bads = ["lfpx2", "lfpx11", "lfpx50"]  # lfpx11 is Day2-only
    flagged = gates.flagged_day2_only_pairs(canonical, day1_bads, day2_bads)
    assert flagged == ["lfpx10-lfpx11"]

    # Case-insensitive contact matching
    flagged2 = gates.flagged_day2_only_pairs(
        ["LFPx10-LFPx11"],
        ["LFPx2"],
        ["LFPx11"],
    )
    assert flagged2 == ["LFPx10-LFPx11"]
