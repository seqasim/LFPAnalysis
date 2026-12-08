#!/usr/bin/env python3
"""Rebuild Memory Bandit epochs with slopes_v2 / offsets_v2.

Day 1 (gambling + memory), written to EphysAnalyses/<subject>/neural/Day1/:
  gamble_start, choice_time, feedback_start, baseline_start, cue_on, baseline_start_mem

Day 2 (memory only), written to EMU/MemoryBandit/<subject>/neural/Day2/:
  cue_on, baseline_start_mem

Windows match the saved epochs (core window plus a 1 s buffer):
  gamble_start [-1, 0], choice_time [0, 1], feedback_start [0, 1.5],
  baseline_start / baseline_start_mem [0, 0.75], cue_on [0, 1].

Sessions with an empty v2 sync entry are skipped. If the BRAIN project volume
is mounted, the same files are also copied into each patient's folder.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

EMU_ROOT = Path("/Volumes/T7 Shield/projects/guLab/Salman/EMU")
MEMORY_ROOT = EMU_ROOT / "MemoryBandit"
EPHYS_ROOT = Path("/Volumes/T7 Shield/projects/guLab/Salman/EphysAnalyses")
BEHAV_ROOT = Path("/Volumes/T7 Shield/scratch/MemoryBandit/Salma/behav")
BRAIN_ROOT = Path("/Volumes/BRAIN/projects/MemoryBandit_Day2Project")
SLOPES_V2 = EMU_ROOT / "slopes_v2.json"
OFFSETS_V2 = EMU_ROOT / "offsets_v2.json"

COHORT = (
    "MS016",
    "MS017",
    "MS019",
    "MS020",
    "MS023",
    "MS025",
    "MS026",
    "MS030",
    "MS035",
    "MS036",
    "UI001",
    "UI002",
    "UI006",
    "UI007",
)

BUFFER_S = 1.0
# event -> (source, column or derived, tmin, tmax) before buffer
DAY1_EVENTS = (
    ("gamble_start", "gambling", "gamble_start", -1.0, 0.0),
    ("choice_time", "gambling", "choice_time", 0.0, 1.0),
    ("feedback_start", "gambling", "feedback_start", 0.0, 1.5),
    ("baseline_start", "gambling", "baseline_start", 0.0, 0.75),
    ("cue_on", "memory", "cue_on", 0.0, 1.0),
    ("baseline_start_mem", "memory", "baseline_start_mem", 0.0, 0.75),
)
DAY2_EVENTS = (
    ("cue_on", "memory", "cue_on", 0.0, 1.0),
    ("baseline_start_mem", "memory", "baseline_start_mem", 0.0, 0.75),
)


def _sync(slopes: dict, offsets: dict, subject: str, day: str) -> tuple[float, float] | None:
    slope = (slopes.get(subject) or {}).get(day) or []
    offset = (offsets.get(subject) or {}).get(day) or []
    if not slope or not offset:
        return None
    return float(slope[0]), float(offset[0])


def _memory(subject: str, day: str) -> pd.DataFrame:
    path = BEHAV_ROOT / f"memory_df_{subject}_{day}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _gambling(subject: str) -> pd.DataFrame:
    path = BEHAV_ROOT / f"gambling_df_{subject}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    frame["choice_time"] = frame["gamble_start"].astype(float) + frame["rt"].astype(float)
    return frame


def _times(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        raise KeyError(column)
    values = frame[column].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        n_bad = int((~np.isfinite(values)).sum())
        raise ValueError(f"{column} has {n_bad} non-finite times")
    return values


def _metadata(frame: pd.DataFrame, columns: list[str]) -> dict:
    meta: dict = {}
    for column in columns:
        if column not in frame.columns:
            continue
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            meta[column] = [None if pd.isna(v) else float(v) for v in series]
        else:
            meta[column] = [None if pd.isna(v) else v for v in series]
    return meta


def _epoch(raw, event: str, times: np.ndarray, tmin: float, tmax: float, slope: float, offset: float, metadata: dict):
    from LFPAnalysis import build_event_locked_pipeline_config, run_pipeline

    cfg = build_event_locked_pipeline_config(
        raw,
        file_format="mne",
        event_name=event,
        event_times=times.tolist(),
        reference_method="none",
        artifact_methods=["none"],
        baseline_mode="none",
        tmin=tmin,
        tmax=tmax,
        buffer_s=BUFFER_S,
        slope=slope,
        offset=offset,
        metadata=metadata,
        preload=True,
    )
    result = run_pipeline(cfg)
    epochs = result.epochs
    if epochs is None:
        raise RuntimeError(f"{event}: epoching returned None")
    if len(epochs) != len(times):
        raise RuntimeError(f"{event}: kept {len(epochs)} epochs, expected {len(times)}")
    expected = (tmin - BUFFER_S, tmax + BUFFER_S)
    got = (float(epochs.tmin), float(epochs.tmax))
    if abs(got[0] - expected[0]) > 1e-6 or abs(got[1] - expected[1]) > 1e-6:
        raise RuntimeError(f"{event}: window {got} != {expected}")
    return epochs


def _save(epochs, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(path, overwrite=True, verbose=False)


def _mirror_brain(src: Path, subject: str, day_label: str, filename: str) -> str:
    if not BRAIN_ROOT.exists():
        return ""
    dest = BRAIN_ROOT / subject / "neural" / day_label / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return str(dest)


def _run_day(subject: str, day: str, raw_path: Path, events, slopes, offsets, out_dir: Path, name_fmt: str, brain_day: str) -> list[dict]:
    import mne

    rows: list[dict] = []
    sync = _sync(slopes, offsets, subject, day)
    if sync is None:
        rows.append({"subject": subject, "day": day, "event": "*", "status": "skipped_no_v2_sync"})
        print(f"  {subject} {day}: no v2 sync, skipped")
        return rows
    slope, offset = sync
    if not raw_path.exists():
        rows.append({"subject": subject, "day": day, "event": "*", "status": f"missing_raw:{raw_path}"})
        print(f"  {subject} {day}: missing {raw_path}")
        return rows

    memory = _memory(subject, day)
    gambling = _gambling(subject) if day == "Day1" else None

    print(f"  {subject} {day}: loading {raw_path.name} slope={slope:.8f} offset={offset:.3f}")
    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
    try:
        for event, source, column, tmin, tmax in events:
            row = {
                "subject": subject,
                "day": day,
                "event": event,
                "status": "ok",
                "n": 0,
                "slope": slope,
                "offset": offset,
                "path": "",
                "brain": "",
                "error": "",
            }
            try:
                frame = gambling if source == "gambling" else memory
                times = _times(frame, column)
                if source == "gambling":
                    meta = _metadata(frame, ["gamble_start", "choice_time", "feedback_start", "baseline_start", "rt", "reward", "rpe", "choice"])
                else:
                    meta = _metadata(frame, ["cue_on", "baseline_start_mem", "recog_time", "reward", "rpe", "outcome", "correct"])
                epochs = _epoch(raw, event, times, tmin, tmax, slope, offset, meta)
                filename = name_fmt.format(subject=subject, event=event)
                dest = out_dir / filename
                _save(epochs, dest)
                row["n"] = len(epochs)
                row["path"] = str(dest)
                row["brain"] = _mirror_brain(dest, subject, brain_day, filename)
                print(f"    {event}: n={len(epochs)} [{epochs.tmin}, {epochs.tmax}] -> {dest.name}")
            except Exception as exc:  # noqa: BLE001
                row["status"] = "fail"
                row["error"] = f"{type(exc).__name__}: {exc}"
                print(f"    {event}: FAIL {row['error']}")
            rows.append(row)
    finally:
        del raw
    return rows


def main() -> int:
    slopes = json.loads(SLOPES_V2.read_text())
    offsets = json.loads(OFFSETS_V2.read_text())
    print(f"BRAIN mounted: {BRAIN_ROOT.exists()} ({BRAIN_ROOT})")
    rows: list[dict] = []
    for subject in COHORT:
        print(f"\n=== {subject} ===")
        rows.extend(
            _run_day(
                subject,
                "Day1",
                EPHYS_ROOT / subject / "neural" / "Day1" / "bp_ref_ieeg.fif",
                DAY1_EVENTS,
                slopes,
                offsets,
                EPHYS_ROOT / subject / "neural" / "Day1",
                "{event}-epo.fif",
                "Day 1",
            )
        )
        rows.extend(
            _run_day(
                subject,
                "Day2",
                MEMORY_ROOT / subject / "neural" / "Day2" / "lfp_data_bp.fif",
                DAY2_EVENTS,
                slopes,
                offsets,
                MEMORY_ROOT / subject / "neural" / "Day2",
                "{subject}_{event}-epo.fif",
                "Day 2",
            )
        )
    log = Path(__file__).resolve().parents[1] / "notebooks" / "sync_audit_v2" / "epoch_rerun_v2.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(log, index=False)
    frame = pd.DataFrame(rows)
    print("\n=== SUMMARY ===")
    print(frame.groupby(["day", "status"]).size().to_string())
    fails = frame[frame.status == "fail"]
    if len(fails):
        print(fails[["subject", "day", "event", "error"]].to_string(index=False))
    print(f"log: {log}")
    return 1 if (frame.status == "fail").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
