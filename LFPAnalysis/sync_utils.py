"""Behavioral–neural synchronization helpers (photodiode / TTL)."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import scipy.stats

PhotodiodePolarity = Literal["auto", "rising", "falling"]

DEFAULT_CORRELATION_THRESHOLD = 0.999
DEFAULT_MAX_SLOPE_DEV = 5e-4
DEFAULT_INLIER_TOL_S = 0.05
DEFAULT_MIN_MATCH_FRAC_NEURAL = 0.70
DEFAULT_MIN_MATCH_FRAC_BEH = 0.60
DEFAULT_MAX_DRIFT_MS = 50.0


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


def detect_photodiode_polarity(sig: np.ndarray) -> Literal["rising", "falling"]:
    """Infer whether sync pulses rise from a low baseline or fall from a high one."""
    arr = np.asarray(sig, dtype=float).ravel()
    if arr.size == 0:
        return "rising"
    lo, hi = np.quantile(arr, [0.05, 0.95])
    mid = 0.5 * (lo + hi)
    frac_hi = float(np.mean(arr > mid))
    return "falling" if frac_hi > 0.5 else "rising"


def _extract_photodiode_signal(mne_sync) -> np.ndarray:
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
        return np.asarray(raw[0], dtype=float).ravel()
    if raw.ndim == 1:
        return np.asarray(raw, dtype=float).ravel()
    raise ValueError(
        f"Photodiode signal must be 1-D or (n_channels, n_times); got shape {raw.shape}."
    )


def get_neural_ts_photodiode(
    mne_sync,
    smoothSize: int = 11,
    height: float = 0.5,
    polarity: PhotodiodePolarity = "auto",
):
    """Extract neural timestamps from a photodiode signal.

    Accepts 1-D arrays or MNE Raw-like objects whose ``_data`` / ``get_data()``
    returns shape ``(n_channels, n_times)``. When multiple channels are present,
    the first channel is used.

    ``polarity="auto"`` inspects the baseline: a high baseline (inverted diode,
    as in MS035/MS036) is treated as ``"falling"`` so pulse *onsets* are marked
    rather than offsets ~500 ms later. Timestamps use leading-edge window
    alignment (onset of the smoothing window).
    """
    sig = _extract_photodiode_signal(mne_sync)
    if sig.size == 0:
        return np.asarray([], dtype=float)

    if polarity == "auto":
        polarity = detect_photodiode_polarity(sig)
    if polarity not in {"rising", "falling"}:
        raise ValueError(f"Unsupported photodiode polarity '{polarity}'.")

    smoothed = moving_average(sig, n=smoothSize, axis=0)
    info = getattr(mne_sync, "info", None)
    sfreq = float(info["sfreq"]) if info is not None and "sfreq" in info else 1.0
    # Leading-edge alignment: label the crossing at the start of the MA window.
    timestamp = np.arange(len(smoothed), dtype=float) / sfreq
    zsig = scipy.stats.zscore(smoothed)
    if polarity == "falling":
        zsig = -zsig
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


def _nearest_residuals(beh: np.ndarray, neural: np.ndarray, slope: float, offset: float):
    pred = np.asarray(beh, dtype=float) * float(slope) + float(offset)
    neural = np.asarray(neural, dtype=float)
    if neural.size == 0:
        return pred, np.full(pred.shape, np.nan), np.full(pred.shape, -1, dtype=int)
    if neural.size == 1:
        return pred, neural[0] - pred, np.zeros(pred.shape, dtype=int)
    index = np.clip(np.searchsorted(neural, pred), 1, neural.size - 1)
    left = neural[index - 1]
    right = neural[index]
    use_left = np.abs(pred - left) <= np.abs(pred - right)
    chosen = np.where(use_left, index - 1, index).astype(int)
    return pred, neural[chosen] - pred, chosen


def unique_matched_indices(
    beh_ts,
    neural_ts,
    slope: float,
    offset: float,
    *,
    inlier_tol_s: float = DEFAULT_INLIER_TOL_S,
) -> np.ndarray:
    """Return behaviour indices uniquely matched to a neural pulse within ``inlier_tol_s``."""
    beh = np.asarray(beh_ts, dtype=float).ravel()
    neural = np.asarray(neural_ts, dtype=float).ravel()
    _pred, resid, chosen = _nearest_residuals(beh, neural, slope, offset)
    order = np.argsort(np.abs(resid))
    used_beh: set[int] = set()
    used_neural: set[int] = set()
    keep: list[int] = []
    for index in order:
        if not np.isfinite(resid[index]) or abs(resid[index]) > inlier_tol_s:
            continue
        beh_i = int(index)
        neural_i = int(chosen[index])
        if beh_i in used_beh or neural_i in used_neural:
            continue
        used_beh.add(beh_i)
        used_neural.add(neural_i)
        keep.append(beh_i)
    if not keep:
        return np.asarray([], dtype=int)
    keep_arr = np.asarray(keep, dtype=int)
    return keep_arr[np.argsort(beh[keep_arr])]


def verify_sync_alignment(
    beh_ts,
    neural_ts,
    slope: float,
    offset: float,
    *,
    max_slope_dev: float = DEFAULT_MAX_SLOPE_DEV,
    inlier_tol_s: float = DEFAULT_INLIER_TOL_S,
    min_match_frac_neural: float = DEFAULT_MIN_MATCH_FRAC_NEURAL,
    min_match_frac_beh: float = DEFAULT_MIN_MATCH_FRAC_BEH,
    max_drift_ms: float = DEFAULT_MAX_DRIFT_MS,
) -> dict[str, Any]:
    """Check that a sync line tracks uniquely matched pulses without a ramp."""
    beh = np.asarray(beh_ts, dtype=float).ravel()
    neural = np.asarray(neural_ts, dtype=float).ravel()
    slope_dev = abs(float(slope) - 1.0)
    keep = unique_matched_indices(beh, neural, slope, offset, inlier_tol_s=inlier_tol_s)
    n_matched = int(keep.size)
    match_frac_neural = float(n_matched / neural.size) if neural.size else float("nan")
    match_frac_beh = float(n_matched / beh.size) if beh.size else float("nan")
    if n_matched:
        _pred, resid, _chosen = _nearest_residuals(beh, neural, slope, offset)
        matched = resid[keep]
        k = max(1, n_matched // 10)
        inlier_median_ms = float(np.median(matched) * 1e3)
        inlier_drift_ms = float((matched[-k:].mean() - matched[:k].mean()) * 1e3)
    else:
        inlier_median_ms = float("nan")
        inlier_drift_ms = float("nan")

    reasons: list[str] = []
    if slope_dev > max_slope_dev:
        reasons.append(f"slope_dev={slope_dev:.6g}>{max_slope_dev}")
    if not np.isfinite(match_frac_neural) or match_frac_neural < min_match_frac_neural:
        reasons.append(
            f"match_frac_neural={match_frac_neural:.3f}<{min_match_frac_neural}"
        )
    if not np.isfinite(match_frac_beh) or match_frac_beh < min_match_frac_beh:
        reasons.append(f"match_frac_beh={match_frac_beh:.3f}<{min_match_frac_beh}")
    if not np.isfinite(inlier_drift_ms) or abs(inlier_drift_ms) > max_drift_ms:
        reasons.append(f"drift_ms={inlier_drift_ms:.1f}>{max_drift_ms}")
    return {
        "passed": not reasons,
        "reason": "; ".join(reasons) if reasons else "",
        "n_matched": n_matched,
        "match_frac_neural": match_frac_neural,
        "match_frac_beh": match_frac_beh,
        "inlier_median_ms": inlier_median_ms,
        "inlier_drift_ms": inlier_drift_ms,
        "slope_dev": slope_dev,
        "slope": float(slope),
        "offset": float(offset),
    }


def refine_sync_matched_pulses(
    beh_ts,
    neural_ts,
    slope: float,
    offset: float,
    *,
    tol0: float = 0.5,
    min_tol: float = 0.01,
    iters: int = 8,
    inlier_tol_s: float = DEFAULT_INLIER_TOL_S,
) -> tuple[float, float, int] | None:
    """Iteratively refit slope/offset on uniquely matched pulses."""
    beh = np.asarray(beh_ts, dtype=float).ravel()
    neural = np.asarray(neural_ts, dtype=float).ravel()
    slope_i = float(slope)
    offset_i = float(offset)
    tol = float(tol0)
    used = 0
    for _ in range(iters):
        keep = unique_matched_indices(beh, neural, slope_i, offset_i, inlier_tol_s=tol)
        if keep.size < 10:
            return None
        _pred, resid, chosen = _nearest_residuals(beh, neural, slope_i, offset_i)
        result = scipy.stats.linregress(beh[keep], neural[chosen[keep]])
        slope_i = float(result.slope)
        offset_i = float(result.intercept)
        used = int(keep.size)
        tol = max(tol / 3.0, min_tol)
    final = unique_matched_indices(
        beh, neural, slope_i, offset_i, inlier_tol_s=inlier_tol_s
    )
    if final.size < 10 or abs(slope_i - 1.0) > 0.02:
        return None
    return slope_i, offset_i, used


def synchronize_data_robust(
    beh_ts=None,
    neural_ts=None,
    window_size: int = 15,
    step_size: int = 1,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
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


def synchronize_and_verify(
    beh_ts,
    neural_ts,
    *,
    window_size: int = 15,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    refine: bool = True,
    verify: bool = True,
    max_slope_dev: float = DEFAULT_MAX_SLOPE_DEV,
    inlier_tol_s: float = DEFAULT_INLIER_TOL_S,
    min_match_frac_neural: float = DEFAULT_MIN_MATCH_FRAC_NEURAL,
    min_match_frac_beh: float = DEFAULT_MIN_MATCH_FRAC_BEH,
    max_drift_ms: float = DEFAULT_MAX_DRIFT_MS,
) -> tuple[float, float, float, dict[str, Any]]:
    """Fit a robust sync, optionally refit on matched pulses, then verify."""
    slope, offset, r_value = synchronize_data_robust(
        beh_ts=beh_ts,
        neural_ts=neural_ts,
        window_size=window_size,
        correlation_threshold=correlation_threshold,
    )
    if refine:
        refined = refine_sync_matched_pulses(
            beh_ts,
            neural_ts,
            slope,
            offset,
            inlier_tol_s=inlier_tol_s,
        )
        if refined is not None:
            slope, offset, _used = refined
            # Recompute r on the uniquely matched set for provenance.
            keep = unique_matched_indices(
                beh_ts, neural_ts, slope, offset, inlier_tol_s=inlier_tol_s
            )
            if keep.size >= 2:
                _pred, _resid, chosen = _nearest_residuals(
                    np.asarray(beh_ts, dtype=float),
                    np.asarray(neural_ts, dtype=float),
                    slope,
                    offset,
                )
                _s, _o, r_value = sync_matched_pulses(
                    np.asarray(beh_ts, dtype=float)[keep],
                    np.asarray(neural_ts, dtype=float)[chosen[keep]],
                )
    diagnostics = verify_sync_alignment(
        beh_ts,
        neural_ts,
        slope,
        offset,
        max_slope_dev=max_slope_dev,
        inlier_tol_s=inlier_tol_s,
        min_match_frac_neural=min_match_frac_neural,
        min_match_frac_beh=min_match_frac_beh,
        max_drift_ms=max_drift_ms,
    )
    if verify and not diagnostics["passed"]:
        raise ValueError(
            f"Sync failed verification: {diagnostics['reason']} "
            f"(slope={slope:.8f}, offset={offset:.4f}, r={float(r_value):.6f})"
        )
    return float(slope), float(offset), float(r_value), diagnostics


def synchronize_data(
    beh_ts=None,
    mne_sync=None,
    smoothSize: int = 11,
    windSize: int = 15,
    height: float = 0.5,
    sync_source: str = "photodiode",
    polarity: PhotodiodePolarity = "auto",
):
    """Synchronize behavioral timestamps with MNE photodiode / TTL data."""
    if isinstance(sync_source, str):
        if sync_source == "photodiode":
            neural_ts = get_neural_ts_photodiode(
                mne_sync, smoothSize, height, polarity=polarity
            )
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
                beh_ts,
                neural_ts,
                window_size=working_wind,
                step_size=1,
                correlation_threshold=DEFAULT_CORRELATION_THRESHOLD,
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
