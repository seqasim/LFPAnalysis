#!/usr/bin/env python3
"""Audit Day 1/Day 2 MS+UI syncs and optionally write versioned sync tables.

Read-only on raw neural/behavior and saved epochs. With ``--write``, emits:

  EMU/slopes_v2.json
  EMU/offsets_v2.json
  EMU/sync_audit_v2.csv

leaving the 2024-10-31 ``slopes.json`` / ``offsets.json`` and all ``*-epo.fif``
files untouched. Diagnostic overlays go under ``notebooks/sync_audit_v2/plots/``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
EMU_ROOT = Path("/Volumes/T7 Shield/projects/guLab/Salman/EMU")
MEMORY_ROOT = EMU_ROOT / "MemoryBandit"
EPHYS_ROOT = Path("/Volumes/T7 Shield/projects/guLab/Salman/EphysAnalyses")
BEHAV_ROOT = Path("/Volumes/T7 Shield/scratch/MemoryBandit/Salma/behav")
OLD_SLOPES = EMU_ROOT / "slopes.json"
OLD_OFFSETS = EMU_ROOT / "offsets.json"
OUT_DIR = REPO_ROOT / "notebooks" / "sync_audit_v2"
PLOT_DIR = OUT_DIR / "plots"

MS_DAY2 = (
    "MS015",
    "MS016",
    "MS017",
    "MS019",
    "MS020",
    "MS023",
    "MS024",
    "MS025",
    "MS026",
    "MS030",
    "MS035",
    "MS036",
    "MS038",
)
UI_DAY2 = ("UI001", "UI002", "UI006", "UI007")

UI_DAY1_PAIRS = (
    ("MB1_intro_text1.started", "TTL_1.started"),
    ("MB1_intro_text2.started", "TTL_2.started"),
    ("MB1_fixation_cross.started", "TTL_3.started"),
    ("MB1_polygon.started", "TTL_4.started"),
    ("MB1_face.started", "TTL_5.started"),
    ("MB1_ITI_cross.started", "TTL_6.started"),
    ("MB1_end_text.started", "TTL_7.started"),
    ("MEM2_intro_text1.started", "TTL_9.started"),
    ("MEM2_intro_text2.started", "TTL_10.started"),
    ("MEM2_jitter.started", "TTL_11.started"),
    ("MEM2_conf_text.started", "TTL_12.started"),
    ("MEM2_end_text.started", "TTL_13.started"),
)

HEIGHTS = tuple(np.round(np.arange(0.25, 3.01, 0.25), 2))
SMOOTH_SIZE = 11
COUNT_RATIO_MIN = 0.70
COUNT_RATIO_MAX = 1.50
INLIER_TOL_S = 0.05
MAX_DRIFT_MS = 50.0
TAG_OK = "OK (<=50ms)"
TAG_DRIFT = "DRIFT (>50ms ramp)"
TAG_OFFSET = "OFFSET (>50ms shift)"
TAG_EMPTY = "EMPTY_IN_OLD_TABLE"
TAG_UNASSESSABLE = "UNASSESSABLE"


def _real(paths) -> list[Path]:
    return [p for p in paths if not p.name.startswith(".")]


def _segment_suffix(path: Path) -> str:
    match = re.search(r"(_\d{4})(?:\.|$)", path.name)
    return match.group(1) if match else ""


def load_old_tables() -> tuple[dict, dict]:
    with OLD_SLOPES.open("rb") as handle:
        slopes = pickle.load(handle)
    with OLD_OFFSETS.open("rb") as handle:
        offsets = pickle.load(handle)
    return slopes, offsets


def stored_sync(slopes: dict, offsets: dict, subject: str, day: str) -> tuple[float, float] | None:
    slope_list = slopes.get(subject, {}).get(day, [])
    offset_list = offsets.get(subject, {}).get(day, [])
    if not slope_list or not offset_list:
        return None
    return float(slope_list[0]), float(offset_list[0])


def session_inventory(slopes: dict) -> list[tuple[str, str]]:
    day1 = [(subject, "Day1") for subject in sorted(slopes)]
    day2 = [(subject, "Day2") for subject in list(MS_DAY2) + list(UI_DAY2)]
    return day1 + day2


def _day1_behavior_csv(subject: str) -> Path | None:
    day1 = MEMORY_ROOT / subject / "behav" / "Day1"
    csvs = _real(sorted(day1.glob("*.csv"))) if day1.exists() else []
    if not csvs:
        return None
    for path in csvs:
        header = pd.read_csv(path, nrows=0).columns
        if any(str(c).startswith("sync") and str(c).endswith(".started") for c in header):
            return path
        if any(str(c).startswith("TTL_") for c in header):
            return path
    return csvs[0]


def _ms_day2_psychopy_csv(subject: str) -> Path | None:
    day2 = MEMORY_ROOT / subject / "behav" / "Day2"
    if not day2.exists():
        return None
    csvs = _real(sorted(day2.glob("*.csv")))
    for path in csvs:
        header = pd.read_csv(path, nrows=0).columns
        if any(str(c).startswith("sync") and str(c).endswith(".started") for c in header):
            return path
    return csvs[0] if csvs else None


def _ui_day2_behavior_csv(subject: str) -> Path | None:
    candidates = [
        BEHAV_ROOT / f"memory_df_{subject}_Day2.csv",
        BEHAV_ROOT / f"memory_df_{subject}_day2.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def behavior_pulses(subject: str, day: str) -> tuple[np.ndarray, str, str]:
    if day == "Day1":
        path = _day1_behavior_csv(subject)
        if path is None:
            return np.asarray([], dtype=float), "missing_csv", ""
        frame = pd.read_csv(path)
        if subject.startswith("UI"):
            values: list[float] = []
            for like, _ttl in UI_DAY1_PAIRS:
                matched = frame.filter(like=like).dropna().to_numpy()
                values.extend(float(np.asarray(x).ravel()[0]) for x in matched if np.size(x))
            recipe = "ui_mb_event_columns"
        else:
            columns = [
                c
                for c in frame.columns
                if str(c).startswith("sync") and str(c).endswith(".started")
            ]
            if not columns:
                return np.asarray([], dtype=float), "no_sync_columns", str(path)
            values = [float(v) for v in frame[columns].to_numpy(dtype=float).ravel() if np.isfinite(v)]
            recipe = "ms_sync_started_columns"
        pulses = np.unique(np.round(np.asarray(values, dtype=float), 6))
        return np.sort(pulses), recipe, str(path)

    # Day 2
    if subject.startswith("MS"):
        path = _ms_day2_psychopy_csv(subject)
        if path is None:
            return np.asarray([], dtype=float), "missing_day2_psychopy", ""
        frame = pd.read_csv(path)
        columns = [
            c for c in frame.columns if str(c).startswith("sync") and str(c).endswith(".started")
        ]
        if not columns:
            return np.asarray([], dtype=float), "no_sync_columns", str(path)
        values = [float(v) for v in frame[columns].to_numpy(dtype=float).ravel() if np.isfinite(v)]
        pulses = np.unique(np.round(np.asarray(values, dtype=float), 6))
        return np.sort(pulses), "ms_day2_sync_started", str(path)

    path = _ui_day2_behavior_csv(subject)
    if path is None:
        return np.asarray([], dtype=float), "missing_memory_df_day2", ""
    frame = pd.read_csv(path)
    for col in ("cue_on", "baseline_start_mem"):
        if col not in frame.columns:
            return np.asarray([], dtype=float), f"missing_{col}", str(path)
    pulses = np.sort(
        np.concatenate(
            [
                frame["baseline_start_mem"].to_numpy(dtype=float),
                frame["cue_on"].to_numpy(dtype=float),
            ]
        )
    )
    pulses = pulses[np.isfinite(pulses)]
    return pulses, "ui_day2_cue_baseline", str(path)


def photodiode_raw(subject: str, day: str):
    import mne

    path = MEMORY_ROOT / subject / "neural" / day / "photodiode.fif"
    if not path.exists():
        return None, "missing_photodiode.fif"
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    return raw, path.name


def ttl_pulses_day1(subject: str) -> tuple[np.ndarray, str, dict[str, Any]]:
    from LFPAnalysis import nlx_utils

    day1 = MEMORY_ROOT / subject / "neural" / "Day1"
    nevs = _real(sorted(day1.glob("*.nev"))) if day1.exists() else []
    if len(nevs) != 1:
        return np.asarray([], dtype=float), f"nev_count={len(nevs)}", {}
    nev = nlx_utils.load_nev(str(nevs[0]))
    records = nev["records"]
    t0 = float(records["TimeStamp"][0]) * 1e-6
    ttl = records["TimeStamp"][records["ttl"] == 1].astype(np.float64) * 1e-6 - t0
    meta = {"nev": nevs[0].name, "nev_t0": t0, "ncs_t0": None, "t0_delta_s": None}
    return np.asarray(ttl, dtype=float), nevs[0].name, meta


def ttl_pulses_day2_ui(subject: str) -> tuple[np.ndarray, str, dict[str, Any]]:
    from LFPAnalysis import nlx_utils

    day2 = MEMORY_ROOT / subject / "neural" / "Day2"
    if not day2.exists():
        return np.asarray([], dtype=float), "missing_day2_dir", {}
    nevs = _real(sorted(day2.glob("Events*.nev")))
    if len(nevs) != 1:
        return np.asarray([], dtype=float), f"nev_count={len(nevs)}", {}
    nev_path = nevs[0]
    probes = [
        p
        for p in _real(sorted(day2.glob("LFPx1*.ncs")))
        if p.stem.split("_")[0].lower() == "lfpx1"
    ]
    meta: dict[str, Any] = {"nev": nev_path.name, "ncs": None, "nev_t0": None, "ncs_t0": None}
    if probes:
        ncs_path = probes[0]
        meta["ncs"] = ncs_path.name
        with open(ncs_path, "rb") as fid:
            nlx_utils.read_header(fid)
            ncs_records = nlx_utils.read_records(fid, nlx_utils.NCS_RECORD)
        ncs_t0 = float(ncs_records["TimeStamp"][0]) * 1e-6
        meta["ncs_t0"] = ncs_t0
        t0 = ncs_t0
    else:
        t0 = None

    nev = nlx_utils.load_nev(str(nev_path))
    records = nev["records"]
    nev_t0 = float(records["TimeStamp"][0]) * 1e-6
    meta["nev_t0"] = nev_t0
    if t0 is None:
        t0 = nev_t0
    meta["t0_delta_s"] = float(abs(nev_t0 - t0))
    if probes and meta["t0_delta_s"] > 0.05:
        return np.asarray([], dtype=float), f"nev_ncs_t0_delta={meta['t0_delta_s']:.3f}s", meta
    ttl = records["TimeStamp"][records["ttl"] == 1].astype(np.float64) * 1e-6 - t0
    return np.asarray(ttl, dtype=float), nev_path.name, meta


def choose_photodiode_onsets(raw, beh: np.ndarray) -> tuple[np.ndarray, float, str, str]:
    """Height sweep inside onset-count band; polarity auto."""
    from LFPAnalysis import sync_utils

    polarity = sync_utils.detect_photodiode_polarity(sync_utils._extract_photodiode_signal(raw))
    best_ts = np.asarray([], dtype=float)
    best_height = float("nan")
    best_note = "no_height_in_band"
    best_score = -1.0
    for height in HEIGHTS:
        ts = np.asarray(
            sync_utils.get_neural_ts_photodiode(
                raw, smoothSize=SMOOTH_SIZE, height=float(height), polarity=polarity
            ),
            dtype=float,
        )
        if beh.size == 0 or ts.size == 0:
            continue
        ratio = ts.size / beh.size
        if not (COUNT_RATIO_MIN <= ratio <= COUNT_RATIO_MAX):
            continue
        # Prefer counts closest to behaviour, then denser coverage.
        score = -abs(ratio - 1.0) + 0.01 * min(ts.size, beh.size)
        if score > best_score:
            best_score = score
            best_ts = ts
            best_height = float(height)
            best_note = f"height={height:g};ratio={ratio:.3f}"
    return best_ts, best_height, polarity, best_note


def neural_pulses(
    subject: str, day: str, beh: np.ndarray
) -> tuple[np.ndarray, str, dict[str, Any]]:
    meta: dict[str, Any] = {"source": None, "polarity": None, "height": np.nan, "note": ""}
    if subject.startswith("UI"):
        meta["source"] = "ttl"
        if day == "Day1":
            ts, note, extra = ttl_pulses_day1(subject)
        else:
            ts, note, extra = ttl_pulses_day2_ui(subject)
        meta.update(extra)
        meta["note"] = note
        return ts, note, meta

    meta["source"] = "photodiode"
    raw, note = photodiode_raw(subject, day)
    if raw is None:
        meta["note"] = note
        return np.asarray([], dtype=float), note, meta
    ts, height, polarity, pick_note = choose_photodiode_onsets(raw, beh)
    meta["polarity"] = polarity
    meta["height"] = height
    meta["note"] = pick_note
    meta["raw_note"] = note
    return ts, pick_note, meta


def score_old(
    beh: np.ndarray, neural: np.ndarray, slope: float, offset: float
) -> dict[str, Any]:
    from LFPAnalysis import sync_utils

    diag = sync_utils.verify_sync_alignment(
        beh,
        neural,
        slope,
        offset,
        inlier_tol_s=INLIER_TOL_S,
        max_drift_ms=MAX_DRIFT_MS,
    )
    _pred, resid, _chosen = sync_utils._nearest_residuals(beh, neural, slope, offset)
    valid = np.isfinite(resid)
    if valid.any():
        first_ms = float(resid[valid][0] * 1e3)
        last_ms = float(resid[valid][-1] * 1e3)
        ramp_ms = float((resid[valid][-1] - resid[valid][0]) * 1e3)
    else:
        first_ms = last_ms = ramp_ms = float("nan")
    return {
        **diag,
        "first_trial_err_ms": first_ms,
        "last_trial_err_ms": last_ms,
        "ramp_ms": ramp_ms,
    }


def tag_old(score: dict[str, Any] | None, stored: tuple[float, float] | None) -> str:
    if stored is None:
        return TAG_EMPTY
    if score is None:
        return TAG_UNASSESSABLE
    if not np.isfinite(score.get("match_frac_neural", np.nan)):
        return TAG_UNASSESSABLE
    if score.get("passed"):
        return TAG_OK
    reason = str(score.get("reason", ""))
    drift = score.get("inlier_drift_ms", float("nan"))
    # Prefer matched-pulse drift / slope deviation for DRIFT; raw first-last
    # residual "ramp" is inflated by unmatched edges and is only a hint.
    if "slope_dev" in reason or "drift_ms" in reason:
        return TAG_DRIFT
    if np.isfinite(drift) and abs(float(drift)) > MAX_DRIFT_MS:
        return TAG_DRIFT
    if abs(score.get("inlier_median_ms", 0.0) or 0.0) > MAX_DRIFT_MS or abs(
        score.get("first_trial_err_ms", 0.0) or 0.0
    ) > MAX_DRIFT_MS:
        return TAG_OFFSET
    if "match_frac" in reason:
        return TAG_OFFSET
    return TAG_OFFSET


def fit_new(
    beh: np.ndarray, neural: np.ndarray
) -> tuple[float, float, float, dict[str, Any]] | None:
    from LFPAnalysis import sync_utils

    if beh.size < 12 or neural.size < 12:
        return None
    try:
        return sync_utils.synchronize_and_verify(
            beh,
            neural,
            window_size=15,
            correlation_threshold=0.999,
            refine=True,
            verify=True,
            inlier_tol_s=INLIER_TOL_S,
            max_drift_ms=MAX_DRIFT_MS,
        )
    except ValueError:
        # Fall back: try a few windows, still gated.
        for window in (15, 20, 25, 10):
            try:
                return sync_utils.synchronize_and_verify(
                    beh,
                    neural,
                    window_size=window,
                    correlation_threshold=0.999,
                    refine=True,
                    verify=True,
                    inlier_tol_s=INLIER_TOL_S,
                    max_drift_ms=MAX_DRIFT_MS,
                )
            except ValueError:
                continue
    return None


def epoch_paths(subject: str, day: str) -> list[Path]:
    if day == "Day1":
        root = EPHYS_ROOT / subject / "neural" / "Day1"
    else:
        root = MEMORY_ROOT / subject / "neural" / "Day2"
        # Iowa Day2 exports may also live under scratch.
        iowa = Path(
            f"/Volumes/T7 Shield/scratch/MemoryBandit/Salma/neural/Iowa/{subject}"
        )
        paths = []
        if root.exists():
            paths.extend(_real(sorted(root.glob("*-epo.fif"))))
        if iowa.exists():
            paths.extend(_real(sorted(iowa.glob("*-epo.fif"))))
        return paths
    if not root.exists():
        return []
    return _real(sorted(root.glob("*-epo.fif")))


def inspect_epochs(
    subject: str,
    day: str,
    slope: float | None,
    offset: float | None,
    neural: np.ndarray,
) -> dict[str, Any]:
    """Check whether saved epoch event times track the neural pulse train."""
    from LFPAnalysis import sync_utils

    paths = epoch_paths(subject, day)
    out: dict[str, Any] = {
        "n_epoch_files": len(paths),
        "epoch_files": ";".join(p.name for p in paths[:6]),
        "epoch_median_err_ms": np.nan,
        "epoch_drift_ms": np.nan,
        "epoch_inherited_old_error": False,
    }
    if not paths or slope is None or offset is None or neural.size == 0:
        return out
    errors: list[float] = []
    drifts: list[float] = []
    for path in paths:
        try:
            import mne

            epochs = mne.read_epochs(path, preload=False, verbose=False)
        except Exception as exc:  # noqa: BLE001
            out["epoch_read_error"] = f"{path.name}:{type(exc).__name__}"
            continue
        # Prefer metadata event times when present; else reconstruct from events.
        event_times = None
        meta = getattr(epochs, "metadata", None)
        if meta is not None and len(meta):
            for col in ("cue_on", "baseline_start_mem", "event_time", "onset"):
                if col in meta.columns:
                    event_times = meta[col].to_numpy(dtype=float)
                    break
        if event_times is None:
            # Events already in neural samples; convert to seconds.
            sfreq = float(epochs.info["sfreq"])
            event_times = epochs.events[:, 0].astype(float) / sfreq
        event_times = np.asarray(event_times, dtype=float)
        event_times = event_times[np.isfinite(event_times)]
        if event_times.size == 0:
            continue
        # If metadata stores behaviour times, map through sync; if already neural, skip map.
        # Heuristic: behaviour times are usually < 1e4 and smaller than neural span.
        if np.nanmax(event_times) < max(50.0, float(np.nanmax(neural)) * 0.5):
            mapped = event_times * float(slope) + float(offset)
        else:
            mapped = event_times
        diag = sync_utils.verify_sync_alignment(
            # Treat mapped times as "beh" already in neural clock → identity line.
            mapped,
            neural,
            slope=1.0,
            offset=0.0,
            inlier_tol_s=INLIER_TOL_S,
            max_drift_ms=MAX_DRIFT_MS,
            min_match_frac_neural=0.2,
            min_match_frac_beh=0.2,
        )
        if np.isfinite(diag["inlier_median_ms"]):
            errors.append(float(diag["inlier_median_ms"]))
        if np.isfinite(diag["inlier_drift_ms"]):
            drifts.append(float(diag["inlier_drift_ms"]))
    if errors:
        out["epoch_median_err_ms"] = float(np.median(np.abs(errors)))
        out["epoch_inherited_old_error"] = abs(out["epoch_median_err_ms"]) > MAX_DRIFT_MS
    if drifts:
        out["epoch_drift_ms"] = float(np.median(drifts))
        if abs(out["epoch_drift_ms"]) > MAX_DRIFT_MS:
            out["epoch_inherited_old_error"] = True
    return out


def plot_session(
    subject: str,
    day: str,
    beh: np.ndarray,
    neural: np.ndarray,
    old: tuple[float, float] | None,
    new: tuple[float, float] | None,
    tag: str,
) -> Path | None:
    if beh.size == 0 or neural.size == 0:
        return None
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    ax = axes[0]
    ax.eventplot([beh], lineoffsets=[1.0], linelengths=[0.6], colors=["C0"], label="beh")
    ax.eventplot([neural], lineoffsets=[0.0], linelengths=[0.6], colors=["C1"], label="neural")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["neural", "beh"])
    ax.set_title(f"{subject} {day}  [{tag}]")
    ax.legend(loc="upper right")

    ax2 = axes[1]
    for label, sync, color in (
        ("old", old, "C3"),
        ("new", new, "C2"),
    ):
        if sync is None:
            continue
        slope, offset = sync
        pred = beh * slope + offset
        if neural.size:
            idx = np.clip(np.searchsorted(neural, pred), 1, neural.size - 1)
            left = neural[idx - 1]
            right = neural[idx]
            use_left = np.abs(pred - left) <= np.abs(pred - right)
            resid_ms = (np.where(use_left, left, right) - pred) * 1e3
            ax2.plot(beh, resid_ms, ".", color=color, alpha=0.7, label=f"{label} resid")
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.axhline(MAX_DRIFT_MS, color="gray", ls="--", lw=0.8)
    ax2.axhline(-MAX_DRIFT_MS, color="gray", ls="--", lw=0.8)
    ax2.set_xlabel("behaviour time (s)")
    ax2.set_ylabel("nearest neural − predicted (ms)")
    ax2.legend(loc="best")
    fig.tight_layout()
    out = PLOT_DIR / f"{subject}_{day}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def audit_session(subject: str, day: str, slopes: dict, offsets: dict) -> dict[str, Any]:
    row: dict[str, Any] = {
        "subject": subject,
        "day": day,
        "cohort": "UI" if subject.startswith("UI") else "MS",
        "old_tag": TAG_UNASSESSABLE,
        "beh_recipe": "",
        "beh_path": "",
        "n_beh": 0,
        "n_neural": 0,
        "neural_source": "",
        "polarity": None,
        "height": np.nan,
        "neural_note": "",
        "old_slope": np.nan,
        "old_offset": np.nan,
        "old_passed": False,
        "old_reason": "",
        "old_match_frac_neural": np.nan,
        "old_match_frac_beh": np.nan,
        "old_median_ms": np.nan,
        "old_drift_ms": np.nan,
        "old_first_ms": np.nan,
        "old_last_ms": np.nan,
        "old_ramp_ms": np.nan,
        "new_slope": np.nan,
        "new_offset": np.nan,
        "new_r": np.nan,
        "new_passed": False,
        "new_reason": "",
        "new_match_frac_neural": np.nan,
        "new_match_frac_beh": np.nan,
        "new_median_ms": np.nan,
        "new_drift_ms": np.nan,
        "n_epoch_files": 0,
        "epoch_files": "",
        "epoch_median_err_ms": np.nan,
        "epoch_drift_ms": np.nan,
        "epoch_inherited_old_error": False,
        "plot_path": "",
        "error": "",
    }
    try:
        beh, recipe, beh_path = behavior_pulses(subject, day)
        row["beh_recipe"] = recipe
        row["beh_path"] = beh_path
        row["n_beh"] = int(beh.size)
        neural, neural_note, neural_meta = neural_pulses(subject, day, beh)
        row["n_neural"] = int(neural.size)
        row["neural_source"] = neural_meta.get("source")
        row["polarity"] = neural_meta.get("polarity")
        row["height"] = neural_meta.get("height", np.nan)
        row["neural_note"] = neural_note

        stored = stored_sync(slopes, offsets, subject, day)
        if stored is not None:
            row["old_slope"], row["old_offset"] = stored

        old_score = None
        if stored is not None and beh.size and neural.size:
            old_score = score_old(beh, neural, stored[0], stored[1])
            row["old_passed"] = bool(old_score["passed"])
            row["old_reason"] = old_score.get("reason", "")
            row["old_match_frac_neural"] = old_score.get("match_frac_neural")
            row["old_match_frac_beh"] = old_score.get("match_frac_beh")
            row["old_median_ms"] = old_score.get("inlier_median_ms")
            row["old_drift_ms"] = old_score.get("inlier_drift_ms")
            row["old_first_ms"] = old_score.get("first_trial_err_ms")
            row["old_last_ms"] = old_score.get("last_trial_err_ms")
            row["old_ramp_ms"] = old_score.get("ramp_ms")

        if beh.size == 0 or neural.size == 0:
            row["old_tag"] = TAG_EMPTY if stored is None else TAG_UNASSESSABLE
        else:
            row["old_tag"] = tag_old(old_score, stored)

        new_fit = None
        if beh.size and neural.size:
            new_fit = fit_new(beh, neural)
        if new_fit is not None:
            slope, offset, r_value, diagnostics = new_fit
            row["new_slope"] = slope
            row["new_offset"] = offset
            row["new_r"] = r_value
            row["new_passed"] = bool(diagnostics["passed"])
            row["new_reason"] = diagnostics.get("reason", "")
            row["new_match_frac_neural"] = diagnostics.get("match_frac_neural")
            row["new_match_frac_beh"] = diagnostics.get("match_frac_beh")
            row["new_median_ms"] = diagnostics.get("inlier_median_ms")
            row["new_drift_ms"] = diagnostics.get("inlier_drift_ms")
        elif beh.size and neural.size:
            row["new_reason"] = "fit_or_verify_failed"

        epoch_info = inspect_epochs(
            subject,
            day,
            None if stored is None else stored[0],
            None if stored is None else stored[1],
            neural,
        )
        row.update(epoch_info)

        plot = plot_session(
            subject,
            day,
            beh,
            neural,
            stored,
            None if new_fit is None else (new_fit[0], new_fit[1]),
            row["old_tag"],
        )
        if plot is not None:
            row["plot_path"] = str(plot)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["old_tag"] = TAG_UNASSESSABLE
    return row


def build_v2_tables(
    frame: pd.DataFrame, slopes_old: dict, offsets_old: dict
) -> tuple[dict, dict, pd.DataFrame]:
    """Fill v2 from verified rebuilds; inherit old entries for UNASSESSABLE only."""
    subjects = sorted(set(slopes_old) | set(frame["subject"]))
    slopes_v2: dict[str, dict[str, list[float]]] = {}
    offsets_v2: dict[str, dict[str, list[float]]] = {}
    for subject in subjects:
        slopes_v2[subject] = {"Day1": [], "Day2": []}
        offsets_v2[subject] = {"Day1": [], "Day2": []}

    sources: list[str] = []
    for _, row in frame.iterrows():
        subject = str(row["subject"])
        day = str(row["day"])
        slopes_v2.setdefault(subject, {"Day1": [], "Day2": []})
        offsets_v2.setdefault(subject, {"Day1": [], "Day2": []})

        if bool(row["new_passed"]) and np.isfinite(row["new_slope"]) and np.isfinite(
            row["new_offset"]
        ):
            slopes_v2[subject][day] = [float(row["new_slope"])]
            offsets_v2[subject][day] = [float(row["new_offset"])]
            sources.append("rebuilt")
            continue

        # Unassessable sessions keep the only available sync rather than going blank.
        if str(row["old_tag"]) == TAG_UNASSESSABLE:
            stored = stored_sync(slopes_old, offsets_old, subject, day)
            if stored is not None:
                slopes_v2[subject][day] = [float(stored[0])]
                offsets_v2[subject][day] = [float(stored[1])]
                sources.append("inherited_old_unassessable")
                continue

        sources.append("empty")

    out = frame.copy()
    out["v2_source"] = sources
    return slopes_v2, offsets_v2, out


def print_breakdown(frame: pd.DataFrame) -> None:
    print("\n=== Sync audit breakdown ===")
    for day in ("Day1", "Day2"):
        sub = frame[frame["day"] == day]
        print(f"\n{day} (n={len(sub)})")
        counts = sub["old_tag"].value_counts(dropna=False)
        for tag, count in counts.items():
            print(f"  {tag}: {int(count)}")
        broken = sub[sub["old_tag"].isin([TAG_DRIFT, TAG_OFFSET])]
        fine = sub[sub["old_tag"] == TAG_OK]
        empty = sub[sub["old_tag"] == TAG_EMPTY]
        un = sub[sub["old_tag"] == TAG_UNASSESSABLE]
        rebuilt = sub[sub["new_passed"]]
        print(f"  rebuilt_passed: {int(rebuilt['new_passed'].sum())}/{len(sub)}")
        if len(broken):
            print("  broken/drifting:")
            for _, row in broken.sort_values(["cohort", "subject"]).iterrows():
                print(
                    f"    {row.subject}: old_slope={row.old_slope:.6f} "
                    f"ramp={row.old_ramp_ms:.1f}ms drift={row.old_drift_ms:.1f}ms "
                    f"new_pass={bool(row.new_passed)} "
                    f"new_slope={row.new_slope if np.isfinite(row.new_slope) else 'NA'}"
                )
        if len(fine):
            print("  fine:", ", ".join(fine["subject"].tolist()))
        if len(empty):
            print("  empty in old table:", ", ".join(empty["subject"].tolist()))
        if len(un):
            print("  unassessable:")
            for _, row in un.iterrows():
                inherited = ""
                if "v2_source" in sub.columns and row["v2_source"] == "inherited_old_unassessable":
                    inherited = " [inherited old → v2]"
                print(
                    f"    {row.subject}: {row.neural_note or row.error or row.beh_recipe}"
                    f"{inherited}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Audit only; do not write EMU v2 files")
    parser.add_argument("--write", action="store_true", help="Write slopes_v2/offsets_v2/sync_audit_v2")
    parser.add_argument("--subjects", nargs="*", default=None, help="Optional subject filter")
    parser.add_argument("--days", nargs="*", default=None, choices=["Day1", "Day2"], help="Optional day filter")
    args = parser.parse_args(argv)
    if not args.write and not args.dry_run:
        # Default to dry-run for safety.
        args.dry_run = True

    slopes, offsets = load_old_tables()
    sessions = session_inventory(slopes)
    if args.subjects:
        wanted = set(args.subjects)
        sessions = [s for s in sessions if s[0] in wanted]
    if args.days:
        days = set(args.days)
        sessions = [s for s in sessions if s[1] in days]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for subject, day in sessions:
        print(f"audit {subject} {day} ...", flush=True)
        rows.append(audit_session(subject, day, slopes, offsets))
    frame = pd.DataFrame(rows)
    audit_csv_local = OUT_DIR / "sync_audit_v2.csv"
    frame.to_csv(audit_csv_local, index=False)
    print(f"wrote local audit csv: {audit_csv_local}")

    slopes_v2, offsets_v2, frame = build_v2_tables(frame, slopes, offsets)
    # Refresh local audit csv with v2_source provenance.
    frame.to_csv(audit_csv_local, index=False)
    print_breakdown(frame)

    if args.write:
        slopes_path = EMU_ROOT / "slopes_v2.json"
        offsets_path = EMU_ROOT / "offsets_v2.json"
        audit_path = EMU_ROOT / "sync_audit_v2.csv"
        slopes_path.write_text(json.dumps(slopes_v2, indent=2) + "\n")
        offsets_path.write_text(json.dumps(offsets_v2, indent=2) + "\n")
        frame.to_csv(audit_path, index=False)
        print(f"wrote {slopes_path}")
        print(f"wrote {offsets_path}")
        print(f"wrote {audit_path}")
        # Sanity: originals untouched.
        assert OLD_SLOPES.exists() and OLD_OFFSETS.exists()
        print("originals left in place:", OLD_SLOPES.name, OLD_OFFSETS.name)
        inherited = frame[frame["v2_source"] == "inherited_old_unassessable"]
        if len(inherited):
            print("inherited old → v2 (unassessable):")
            for _, row in inherited.iterrows():
                print(
                    f"  {row.subject} {row.day}: "
                    f"slope={row.old_slope:.8f}, offset={row.old_offset:.6f}"
                )
    else:
        print("dry-run: skipped writing EMU slopes_v2/offsets_v2/sync_audit_v2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
