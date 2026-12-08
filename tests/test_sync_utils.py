"""Unit tests for synchronization utility functions."""

from __future__ import annotations

import numpy as np
import pytest
from LFPAnalysis import sync_utils


@pytest.mark.unit
def test_moving_average_returns_expected_length():
    data = np.arange(10)
    result = sync_utils.moving_average(data, 3)
    assert len(result) == 8
    assert np.isclose(result[0], 1.0)


@pytest.mark.unit
def test_moving_average_window_of_one_returns_original_values():
    data = np.array([1, 2, 3, 4])
    result = sync_utils.moving_average(data, 1)
    np.testing.assert_array_equal(result, data)


@pytest.mark.unit
def test_get_neural_ts_ttl_reads_positive_timestamps():
    nev_data = {"records": {"ttl": np.array([0, 1, 0, 2]), "TimeStamp": np.array([0, 1_000_000, 2_000_000, 3_000_000])}}
    neural_ts = sync_utils.get_neural_ts_ttl(nev_data)
    np.testing.assert_allclose(neural_ts, np.array([1.0]))


@pytest.mark.unit
def test_get_neural_ts_photodiode_accepts_2d_channel_times():
    """MNE Raw.get_data(picks=0) often returns shape (1, n_times)."""
    sfreq = 100.0
    n_times = 500
    sig = np.zeros((1, n_times), dtype=float)
    # Rising edges at 1.0 s and 2.0 s (sample 100 and 200).
    sig[0, 100:150] = 5.0
    sig[0, 200:250] = 5.0

    class _FakeRaw:
        def __init__(self):
            self.info = {"sfreq": sfreq}
            self._data = sig

        def get_data(self, picks=None):
            if picks is None:
                return self._data
            return self._data[np.atleast_1d(picks)]

    ts = sync_utils.get_neural_ts_photodiode(_FakeRaw(), smoothSize=5, height=0.5)
    assert len(ts) >= 2
    np.testing.assert_allclose(ts[:2], [1.0, 2.0], atol=0.1)


@pytest.mark.unit
def test_normalized_sliding_windows_returns_unit_norm_rows():
    windows = sync_utils._normalized_sliding_windows(np.array([1.0, 3.0, 6.0, 10.0]), window_size=2)
    np.testing.assert_allclose(windows.mean(axis=1), np.zeros(windows.shape[0]))
    np.testing.assert_allclose(np.linalg.norm(windows, axis=1), np.ones(windows.shape[0]))


@pytest.mark.unit
def test_pulsealign_matches_nonuniform_pulse_sequences():
    beh_ts = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0])
    neural_ts = beh_ts + 0.5

    good_beh, good_neural = sync_utils.pulsealign(beh_ts, neural_ts, windSize=3)

    assert len(good_beh) >= 3
    np.testing.assert_allclose(good_neural - good_beh, np.full(len(good_beh), 0.5))


@pytest.mark.unit
def test_pulsealign_accepts_column_vector_beh_timestamps():
    """DataFrame `.values` often yields (N, 1); pulsealign must ravel before np.diff."""
    beh_ts = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0]).reshape(-1, 1)
    neural_ts = beh_ts.ravel() + 0.5

    good_beh, good_neural = sync_utils.pulsealign(beh_ts, neural_ts, windSize=3)

    assert len(good_beh) >= 3
    np.testing.assert_allclose(good_neural - good_beh, np.full(len(good_beh), 0.5))


@pytest.mark.unit
def test_synchronize_data_robust_recovers_linear_offset():
    beh_ts = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0])
    neural_ts = beh_ts + 0.5

    slope, offset, rval = sync_utils.synchronize_data_robust(
        beh_ts=beh_ts,
        neural_ts=neural_ts,
        window_size=3,
        step_size=1,
        correlation_threshold=0.99,
    )

    assert slope == pytest.approx(1.0)
    assert offset == pytest.approx(0.5)
    assert rval == pytest.approx(1.0)


def _fake_photodiode(sig: np.ndarray, sfreq: float = 100.0):
    class _FakeRaw:
        def __init__(self):
            self.info = {"sfreq": sfreq}
            self._data = np.asarray(sig, dtype=float)[None, :]

        def get_data(self, picks=None):
            if picks is None:
                return self._data
            return self._data[np.atleast_1d(picks)]

    return _FakeRaw()


@pytest.mark.unit
def test_detect_photodiode_polarity_falling_for_high_baseline():
    sig = np.ones(1000) * 5.0
    sig[200:250] = 0.0
    sig[400:450] = 0.0
    assert sync_utils.detect_photodiode_polarity(sig) == "falling"


@pytest.mark.unit
def test_detect_photodiode_polarity_rising_for_low_baseline():
    sig = np.zeros(1000)
    sig[200:250] = 5.0
    sig[400:450] = 5.0
    assert sync_utils.detect_photodiode_polarity(sig) == "rising"


@pytest.mark.unit
def test_get_neural_ts_photodiode_auto_negates_inverted_diode():
    """High-baseline diode: pulse onset is a falling edge; auto should mark onsets."""
    sfreq = 100.0
    sig = np.ones(800) * 5.0
    # Pulse low windows start at 2.0 s and 4.0 s.
    sig[200:250] = 0.0
    sig[400:450] = 0.0
    ts = sync_utils.get_neural_ts_photodiode(
        _fake_photodiode(sig, sfreq=sfreq),
        smoothSize=5,
        height=0.5,
        polarity="auto",
    )
    assert len(ts) >= 2
    np.testing.assert_allclose(ts[:2], [2.0, 4.0], atol=0.1)


@pytest.mark.unit
def test_get_neural_ts_photodiode_uses_leading_edge_alignment():
    sfreq = 100.0
    smooth = 11
    sig = np.zeros(500)
    sig[100:150] = 5.0
    ts = sync_utils.get_neural_ts_photodiode(
        _fake_photodiode(sig, sfreq=sfreq),
        smoothSize=smooth,
        height=0.5,
        polarity="rising",
    )
    assert len(ts) >= 1
    # Leading-edge labels the crossing at the start of the MA window (~1.0 s),
    # not (smooth-1)/sfreq later.
    assert ts[0] == pytest.approx(1.0, abs=0.12)


@pytest.mark.unit
def test_verify_sync_alignment_rejects_wrong_slope_ramp():
    beh = np.arange(40, dtype=float) * 5.0 + 10.0
    neural = beh * 1.002 + 12.5  # ~4 s ramp over the session
    diagnostics = sync_utils.verify_sync_alignment(
        beh,
        neural,
        slope=1.002,
        offset=12.5,
        max_slope_dev=5e-4,
        max_drift_ms=50.0,
    )
    assert diagnostics["passed"] is False
    assert "slope_dev" in diagnostics["reason"]


@pytest.mark.unit
def test_verify_sync_alignment_rejects_drift_even_near_unit_slope():
    beh = np.arange(80, dtype=float) * 5.0 + 5.0
    # Slightly wrong slope accumulates ~160 ms of residual ramp over the session.
    true_slope, true_offset = 1.0004, 8.0
    neural = beh * true_slope + true_offset
    bad_slope, bad_offset = 1.0, true_offset
    diagnostics = sync_utils.verify_sync_alignment(
        beh,
        neural,
        slope=bad_slope,
        offset=bad_offset,
        max_slope_dev=5e-3,
        max_drift_ms=50.0,
        inlier_tol_s=0.5,
        min_match_frac_neural=0.5,
        min_match_frac_beh=0.5,
    )
    assert diagnostics["passed"] is False
    assert "drift_ms" in diagnostics["reason"]


@pytest.mark.unit
def test_refine_and_verify_recover_good_irregular_pulses():
    rng = np.random.default_rng(0)
    deltas = 2.0 + rng.uniform(0.2, 1.5, size=40)
    beh = np.concatenate([[10.0], 10.0 + np.cumsum(deltas)])
    slope_true, offset_true = 1.00005, -3.25
    neural = beh * slope_true + offset_true
    # Seed with a slightly wrong line; refine should pull it back.
    refined = sync_utils.refine_sync_matched_pulses(beh, neural, 1.0, -3.0)
    assert refined is not None
    slope, offset, n_used = refined
    assert n_used >= 10
    diagnostics = sync_utils.verify_sync_alignment(beh, neural, slope, offset)
    assert diagnostics["passed"]
    assert slope == pytest.approx(slope_true, abs=1e-4)
    assert offset == pytest.approx(offset_true, abs=1e-2)


@pytest.mark.unit
def test_synchronize_and_verify_rejects_regular_timing_false_match():
    """Periodic trains can yield a high-r wrong slope under loose thresholds."""
    n = 40
    base = np.arange(n, dtype=float) * 5.0 + 10.0
    cue = base + 0.8
    beh = np.sort(np.concatenate([base, cue]))
    slope_true, offset_true = 1.00001, 12.5
    neural = np.concatenate(
        [
            [offset_true - 20.0, offset_true - 5.0],
            beh * slope_true + offset_true,
            [beh[-1] * slope_true + offset_true + 8.0],
        ]
    )
    with pytest.raises(ValueError, match="verification|No matching|failed"):
        sync_utils.synchronize_and_verify(
            beh,
            neural,
            window_size=15,
            correlation_threshold=0.99,
            refine=True,
            verify=True,
            max_slope_dev=5e-4,
            max_drift_ms=50.0,
        )


@pytest.mark.unit
def test_synchronize_data_robust_default_threshold_is_stricter():
    assert sync_utils.DEFAULT_CORRELATION_THRESHOLD == pytest.approx(0.999)
    beh_ts = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0, 45.0])
    neural_ts = beh_ts + 0.5
    slope, offset, rval = sync_utils.synchronize_data_robust(
        beh_ts=beh_ts,
        neural_ts=neural_ts,
        window_size=3,
    )
    assert slope == pytest.approx(1.0)
    assert offset == pytest.approx(0.5)
    assert rval == pytest.approx(1.0)
