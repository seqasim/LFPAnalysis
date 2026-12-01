"""Tests for oscillation utility helpers that require optional analysis dependencies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mne_connectivity")
oscillation_utils = pytest.importorskip("LFPAnalysis.oscillation_utils")


@pytest.mark.unit
@pytest.mark.optional_dep
def test_find_nearest_value_exact_match():
    array = np.array([1.0, 2.5, 3.7, 5.2])
    nearest_val, idx = oscillation_utils.find_nearest_value(array, 3.7)
    assert nearest_val == 3.7
    assert idx == 2


@pytest.mark.unit
@pytest.mark.optional_dep
def test_make_surrogate_arrays_is_deterministic():
    data = np.arange(12, dtype=float).reshape(3, 4)
    first = list(oscillation_utils.make_surrogate_arrays(data, n_shuffles=2, rng_seed=11, return_generator=False))
    second = list(oscillation_utils.make_surrogate_arrays(data, n_shuffles=2, rng_seed=11, return_generator=False))
    assert len(first) == 2
    assert np.array_equal(first[0], second[0])


@pytest.mark.unit
@pytest.mark.optional_dep
def test_make_seed_target_df_does_not_mutate_elec_df_under_cow(synthetic_epochs):
    """Regression test: `.loc` assignment must not raise/warn under pandas CoW,
    and the input elec_df must come back unmodified."""
    elec_df = pd.DataFrame(
        {
            "label": ["l1", "l2"],
            "hemisphere": ["l", "l"],
            "salman_region": ["HPC", "AMY"],
        }
    )
    elec_df_copy = elec_df.copy()

    result = oscillation_utils.make_seed_target_df(elec_df, synthetic_epochs, "HPC", "AMY")

    # The caller's DataFrame must be untouched.
    pd.testing.assert_frame_equal(elec_df, elec_df_copy)

    assert list(result.loc["l", "seed"]) == [0]
    assert list(result.loc["l", "target"]) == [1]


@pytest.mark.unit
@pytest.mark.optional_dep
def test_make_seed_target_df_handles_ndarray_from_pick_channels(monkeypatch, synthetic_epochs):
    """Regression test: mne.pick_channels may return an ndarray; previously a
    non-list return value was appended as a single nested element instead of
    being extended element-wise into the seed/target lists."""
    import mne

    original_pick_channels = mne.pick_channels

    def _as_ndarray_pick_channels(ch_names, include):
        picks = original_pick_channels(ch_names, include)
        return np.asarray(picks)

    monkeypatch.setattr(oscillation_utils.mne, "pick_channels", _as_ndarray_pick_channels)

    elec_df = pd.DataFrame(
        {
            "label": ["l1", "l2"],
            "hemisphere": ["l", "l"],
            "salman_region": ["HPC", "AMY"],
        }
    )

    result = oscillation_utils.make_seed_target_df(elec_df, synthetic_epochs, "HPC", "AMY")

    assert list(result.loc["l", "seed"]) == [0]
    assert list(result.loc["l", "target"]) == [1]


@pytest.mark.unit
@pytest.mark.optional_dep
def test_crop_buffer_seconds_uses_float_division_not_int_truncation(synthetic_epochs):
    """Regression test: a sub-second buffer (e.g. 500 ms) must still crop
    something; the old `int(buf_ms / 1000)` truncated to 0 seconds for any
    buf_ms < 1000, silently disabling the crop."""
    cropped = oscillation_utils._crop_buffer_seconds(synthetic_epochs, 500)
    original_span = synthetic_epochs.tmax - synthetic_epochs.tmin
    cropped_span = cropped.tmax - cropped.tmin
    assert cropped_span == pytest.approx(original_span - 1.0)  # 500ms off each end


@pytest.mark.unit
@pytest.mark.optional_dep
def test_crop_buffer_seconds_does_not_mutate_epochs_input(synthetic_epochs):
    """Regression test: cropping must return a copy, not mutate the caller's
    mne object in place."""
    original_tmin, original_tmax = synthetic_epochs.tmin, synthetic_epochs.tmax
    cropped = oscillation_utils._crop_buffer_seconds(synthetic_epochs, 100)

    assert cropped is not synthetic_epochs
    assert synthetic_epochs.tmin == original_tmin
    assert synthetic_epochs.tmax == original_tmax
    assert cropped.tmin != original_tmin or cropped.tmax != original_tmax


@pytest.mark.unit
@pytest.mark.optional_dep
def test_crop_buffer_seconds_array_does_not_mutate_input():
    """Regression test: cropping a raw array buffer must return a copy."""
    data = np.arange(40, dtype=float).reshape(2, 20)
    original = data.copy()

    cropped = oscillation_utils._crop_buffer_seconds(data, 100, sfreq=10.0)  # 1 sample each side

    assert cropped.shape == (2, 18)
    np.testing.assert_array_equal(data, original)


@pytest.mark.unit
@pytest.mark.optional_dep
def test_crop_buffer_seconds_asymmetric_tuple():
    data = np.arange(40, dtype=float).reshape(2, 20)
    cropped = oscillation_utils._crop_buffer_seconds(data, (100, 300), sfreq=10.0)
    assert cropped.shape == (2, 20 - 1 - 3)


@pytest.mark.unit
@pytest.mark.optional_dep
def test_crop_buffer_seconds_none_returns_seconds_tuple():
    start_s, end_s = oscillation_utils._crop_buffer_seconds(None, (250, 750))
    assert start_s == pytest.approx(0.25)
    assert end_s == pytest.approx(0.75)


@pytest.mark.unit
@pytest.mark.optional_dep
@pytest.mark.parametrize(
    "fn",
    [oscillation_utils.phase_gcmi, oscillation_utils.amp_amp_coupling],
    ids=["phase_gcmi", "amp_amp_coupling"],
)
def test_coupling_filters_signal1_with_freqs1(fn, monkeypatch, synthetic_epochs):
    """Target signal must be filtered with freqs1, not freqs0."""
    import mne

    recorded_bands = []

    def _fake_filter_data(data, sfreq, l_freq=None, h_freq=None, **kwargs):
        recorded_bands.append((l_freq, h_freq))
        return data

    monkeypatch.setattr(mne.filter, "filter_data", _fake_filter_data)

    indices = (np.array([0]), np.array([1]))
    fn(synthetic_epochs, indices, freqs0=(4, 8), freqs1=(70, 100))

    assert recorded_bands[0] == (4, 8)
    assert recorded_bands[1] == (70, 100)


@pytest.mark.unit
@pytest.mark.optional_dep
@pytest.mark.parametrize(
    "fn",
    [oscillation_utils.phase_gcmi, oscillation_utils.amp_amp_coupling],
    ids=["phase_gcmi", "amp_amp_coupling"],
)
def test_coupling_handles_zero_amplitude_hilbert_without_nan(fn, synthetic_epochs):
    """Flat (all-zero) channels must not produce NaN/-inf via zero Hilbert amplitude."""
    epochs = synthetic_epochs.copy()
    epochs._data[:, 0, :] = 0.0

    indices = (np.array([0]), np.array([1]))
    result = fn(epochs, indices, freqs0=(4, 12))

    assert np.isfinite(result).all()
