"""Behavioral–neural synchronization helpers (photodiode / TTL)."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.stats


def moving_average(a, n=11, axis: int = -1):
    """Compute the moving average of ``a`` along ``axis`` with window size ``n``."""
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 0:
        raise ValueError("moving_average requires at least a 1-D array.")
    if axis < 0:
        axis = arr.ndim + axis
    if arr.shape[axis] < n:
        raise ValueError(
            f"moving_average window n={n} exceeds axis length {arr.shape[axis]}."
        )
    moved = np.moveaxis(arr, axis, -1)
    ret = np.cumsum(moved, axis=-1, dtype=float)
    ret[..., n:] = ret[..., n:] - ret[..., :-n]
    return np.moveaxis(ret[..., n - 1 :] / n, -1, axis)


def _normalized_sliding_windows(data, window_size: int, step_size: int = 1) -> np.ndarray:
    """Return z-normalized sliding windows for vectorized correlation."""
    windows = np.lib.stride_tricks.sliding_window_view(
        np.asarray(data, dtype=float).ravel(),
        window_shape=window_size,
    )[::step_size]
    centered = windows - windows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)


def get_neural_ts_photodiode(mne_sync, smoothSize: int = 11, height: float = 0.5):
    """Extract neural timestamps from a photodiode signal.

    Accepts 1-D arrays or MNE Raw-like objects whose ``_data`` / ``get_data()``
    returns shape ``(n_channels, n_times)``. When multiple channels are present,
    the first channel is used.
    """
    if hasattr(mne_sync, "get_data"):
        try:
            raw = np.asarray(mne_sync.get_data(picks=[0]), dtype=float)
        except TypeError:
            raw = np.asarray(mne_sync.get_data(), dtype=float)
    elif hasattr(mne_sync, "_data"):
        raw = np.asarray(mne_sync._data, dtype=float)
    else:
        raw = np.asarray(mne_sync, dtype=float)

    if raw.ndim == 2:
        sig = np.asarray(raw[0], dtype=float).ravel()
    elif raw.ndim == 1:
        sig = np.asarray(raw, dtype=float).ravel()
    else:
        raise ValueError(
            f"Photodiode signal must be 1-D or (n_channels, n_times); got shape {raw.shape}."
        )
    if sig.size == 0:
        return np.asarray([], dtype=float)

    smoothed = moving_average(sig, n=smoothSize, axis=0)
    info = getattr(mne_sync, "info", None)
    sfreq = float(info["sfreq"]) if info is not None and "sfreq" in info else 1.0
    # Align timestamps to the trailing edge of the moving-average window.
    timestamp = (np.arange(len(smoothed)) + (smoothSize - 1)) / sfreq
    zsig = scipy.stats.zscore(smoothed)
    if np.all(np.isnan(zsig)):
        return np.asarray([], dtype=float)
    trig_ix = np.where((zsig[:-1] <= height) * (zsig[1:] > height))[0]
    return np.asarray(timestamp[trig_ix], dtype=float)


def get_neural_ts_ttl(nev_data):
    """Extract neural timestamps from TTL recording (seconds)."""
    return nev_data["records"]["TimeStamp"][nev_data["records"]["ttl"] == 1] * 1e-6


def pulsealign(beh_ms=None, pulses=None, windSize: int = 15):
    """Align behavioral timestamps with EEG pulses."""
    corrThresh = 0.99
    beh_ms = np.asarray(beh_ms, dtype=float).ravel()
    pulses = np.asarray(pulses, dtype=float).ravel()

    eegBlockStart = np.arange(0, len(pulses) - windSize + 1, windSize)
    beh_d = np.diff(beh_ms)
    pulse_d = np.diff(pulses)

    if len(beh_d) < windSize or len(pulse_d) < windSize:
        return np.array([]), np.array([])

    beh_windows = _normalized_sliding_windows(beh_d, windSize)
    blockR = np.zeros(len(eegBlockStart))
    blockBehMatch = np.zeros(len(eegBlockStart), dtype=int)

    for b in range(len(eegBlockStart)):
        eeg_d = pulse_d[eegBlockStart[b] : eegBlockStart[b] + windSize]
        eeg_centered = eeg_d - eeg_d.mean()
        eeg_norm = np.linalg.norm(eeg_centered)
        if eeg_norm == 0:
            blockR[b] = np.nan
            continue
        r = beh_windows @ (eeg_centered / eeg_norm)
        blockR[b] = np.max(r)
        blockBehMatch[b] = np.argmax(r)

    matched_eeg_offsets = []
    matched_beh_ms = []
    for b in np.where(blockR > corrThresh)[0]:
        x = pulses[eegBlockStart[b] : eegBlockStart[b] + windSize]
        y = beh_ms[blockBehMatch[b] : blockBehMatch[b] + windSize]
        slope, offset, rval = sync_matched_pulses(y, x)
        if (rval > corrThresh) and (np.abs(1 - slope) <= 0.05):
            matched_eeg_offsets.append(x)
            matched_beh_ms.append(y)

    if not matched_eeg_offsets:
        return np.array([]), np.array([])

    return np.concatenate(matched_beh_ms), np.concatenate(matched_eeg_offsets)


def sync_matched_pulses(beh_pulse, neural_pulse):
    """Compute slope and offset of linear regression between pulse timestamps."""
    bfix = beh_pulse[0]
    res = scipy.stats.linregress(beh_pulse - bfix, neural_pulse)
    slope = res[0]
    offset = res[1] - bfix * slope
    rval = res[2]
    return slope, offset, rval


def synchronize_data_robust(
    beh_ts=None,
    neural_ts=None,
    window_size: int = 15,
    step_size: int = 1,
    correlation_threshold: float = 0.99,
):
    """Robustly synchronize behavioral and neural timestamps."""
    neural_diff = np.diff(neural_ts)
    beh_diff = np.diff(beh_ts)

    if len(neural_diff) < window_size or len(beh_diff) < window_size:
        raise ValueError("Not enough timestamps to compute robust synchronization.")

    neural_windows = _normalized_sliding_windows(neural_diff, window_size, step_size)
    beh_windows = _normalized_sliding_windows(beh_diff, window_size, step_size)
    neural_starts = np.arange(0, len(neural_diff) - window_size + 1, step_size)
    beh_starts = np.arange(0, len(beh_diff) - window_size + 1, step_size)

    correlation_matrix = neural_windows @ beh_windows.T
    matching_pairs = np.argwhere(correlation_matrix > correlation_threshold)

    matched_neural = []
    matched_beh = []
    for neural_idx, beh_idx in matching_pairs:
        i = neural_starts[neural_idx]
        j = beh_starts[beh_idx]
        neural_matching_window = neural_ts[i : i + window_size + 1]
        beh_matching_window = beh_ts[j : j + window_size + 1]
        slope, offset, rval = sync_matched_pulses(beh_matching_window, neural_matching_window)
        if np.abs(1 - slope) <= 0.05:
            matched_neural.append(neural_matching_window)
            matched_beh.append(beh_matching_window)

    if not matched_neural:
        raise ValueError("No matching epochs exceeded the requested correlation threshold.")

    slope, offset, rval = sync_matched_pulses(
        np.hstack(matched_beh),
        np.hstack(matched_neural),
    )
    return slope, offset, rval


def synchronize_data(
    beh_ts=None,
    mne_sync=None,
    smoothSize: int = 11,
    windSize: int = 15,
    height: float = 0.5,
    sync_source: str = "photodiode",
):
    """Synchronize behavioral timestamps with MNE photodiode / TTL data."""
    if isinstance(sync_source, str):
        if sync_source == "photodiode":
            neural_ts = get_neural_ts_photodiode(mne_sync, smoothSize, height)
            if len(neural_ts) < (len(beh_ts) // 1.5):
                warnings.warn(
                    "Your height parameter may be too strict - consider setting it a little lower"
                )
            if len(neural_ts) > (len(beh_ts) * 1.5):
                warnings.warn(
                    "Your height parameter may be too lenient - consider setting it a little higher"
                )
        elif sync_source == "ttl":
            neural_ts = get_neural_ts_ttl(mne_sync)
        else:
            raise ValueError(f"Unsupported sync_source '{sync_source}'.")
    elif isinstance(sync_source, (np.ndarray, list)):
        neural_ts = sync_source
    else:
        raise TypeError("sync_source must be 'photodiode', 'ttl', or an array of timestamps.")

    rval = 0.0
    working_wind = int(windSize)
    alignment_error: Exception | None = None
    try:
        while (rval < 0.99) and (working_wind < 60):
            if len(beh_ts) != len(neural_ts):
                good_beh_ts, good_neural_ts = pulsealign(
                    beh_ts, neural_ts, windSize=working_wind
                )
                if len(good_beh_ts) == 0:
                    working_wind += 5
                    continue
                slope, offset, rval = sync_matched_pulses(good_beh_ts, good_neural_ts)
            else:
                slope, offset, rval = sync_matched_pulses(beh_ts, neural_ts)
            working_wind += 5
        if rval < 0.99:
            raise ValueError("this sync for subject has failed - running robust synch now")
        return slope, offset
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        alignment_error = exc

    working_wind = int(windSize)
    while (rval < 0.99) and (working_wind < 60):
        try:
            slope, offset, rval = synchronize_data_robust(
                beh_ts, neural_ts, window_size=working_wind, step_size=1
            )
        except ValueError as exc:
            alignment_error = exc
            working_wind += 5
            continue
        working_wind += 5
    if rval < 0.99:
        detail = f" ({alignment_error})" if alignment_error is not None else ""
        raise ValueError(
            f"this sync for subject has failed - CHECK YOUR INPUT DATA{detail}"
        )
    return slope, offset
