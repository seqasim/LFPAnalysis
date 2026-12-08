"""Convincing Day 1 sync evidence plots (read-only on the drive).

Builds the suite described after Phase 0–3: unclipped residuals, matched-only
residuals, predicted markers on the raw sync signal, saved-epoch residuals
against nearest pulses, small-multiple group comparisons, and predicted-vs-
nearest clock plots. Outputs under notebooks/day1_sync_validation/convincing/.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "day1_sync_validation" / "convincing"
AUDIT = ROOT / "notebooks" / "day1_sync_validation"

REFERENCE = ["MS012", "MS016", "MS020", "MS038", "UI001"]
DISAGREE = ["UI002", "UI004", "UI006", "MS035", "MS036"]
BORDERLINE = ["MS023", "MS025"]
FOCUS = REFERENCE + DISAGREE + BORDERLINE


def _load_audit():
    path = ROOT / "scripts" / "validate_day1_sync.py"
    spec = importlib.util.spec_from_file_location("validate_day1_sync", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def nearest(pred: np.ndarray, neural: np.ndarray):
    if neural.size == 0:
        return np.full(pred.shape, np.nan), np.full(pred.shape, -1, dtype=int)
    if neural.size == 1:
        return neural[0] - pred, np.zeros(pred.shape, dtype=int)
    index = np.clip(np.searchsorted(neural, pred), 1, neural.size - 1)
    left = neural[index - 1]
    right = neural[index]
    use_left = np.abs(pred - left) <= np.abs(pred - right)
    chosen = np.where(use_left, index - 1, index).astype(int)
    return neural[chosen] - pred, chosen


def unique_matches(beh: np.ndarray, neural: np.ndarray, slope: float, offset: float, tol: float = 0.05):
    pred = beh * slope + offset
    resid, chosen = nearest(pred, neural)
    order = np.argsort(np.abs(resid))
    used_b: set[int] = set()
    used_n: set[int] = set()
    keep: list[int] = []
    for i in order:
        if not np.isfinite(resid[i]) or abs(resid[i]) > tol:
            continue
        j = int(chosen[i])
        if i in used_b or j in used_n:
            continue
        used_b.add(int(i))
        used_n.add(j)
        keep.append(int(i))
    keep = np.asarray(keep, dtype=int)
    if keep.size:
        keep = keep[np.argsort(beh[keep])]
    return keep, pred, resid, chosen


def subject_row(summary: pd.DataFrame, subject: str):
    rows = summary[summary["subject"] == subject]
    if rows.empty:
        raise KeyError(subject)
    return rows.iloc[0]


def load_pulses(subject: str):
    cache = np.load(AUDIT / "cache" / f"{subject}_pulses.npz")
    return np.asarray(cache["beh"], dtype=float), np.asarray(cache["neural"], dtype=float)


def load_sync_signal(audit, subject: str, row):
    """Return (times, signal) for photodiode, or (ttl_times, None) for TTL."""
    if row["source"] == "photodiode":
        raw, note = audit.photodiode_raw(subject)
        if raw is None:
            return None, None, note
        signal = np.asarray(raw.get_data()[0], dtype=float)
        times = np.arange(signal.size) / float(raw.info["sfreq"])
        del raw
        return times, signal, "photodiode.fif"
    return None, None, "ttl"


def epoch_event_times(audit, subject: str, event: str = "cue_on"):
    import mne

    path = audit.EPHYS_ROOT / subject / "neural" / "Day1" / f"{event}-epo.fif"
    if not path.exists():
        return None, None
    epochs = mne.read_epochs(path, preload=False, verbose=False)
    event_t = epochs.events[:, 0].astype(np.float64) / float(epochs.info["sfreq"])
    beh = None
    if epochs.metadata is not None and event in epochs.metadata.columns:
        beh = pd.to_numeric(epochs.metadata[event], errors="coerce").to_numpy(dtype=float)
    else:
        csv = audit.BEHAV_ROOT / f"memory_df_{subject}_Day1.csv"
        if csv.exists():
            frame = pd.read_csv(csv)
            if event in frame.columns:
                beh = pd.to_numeric(frame[event], errors="coerce").to_numpy(dtype=float)
    del epochs
    return event_t, beh


def plot_unclipped_residuals(subjects: list[str], summary: pd.DataFrame, out_dir: Path):
    for subject in subjects:
        row = subject_row(summary, subject)
        beh, neural = load_pulses(subject)
        if beh.size == 0 or neural.size == 0:
            continue
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
        for ax, slope, offset, color, label in (
            (axes[0], row["stored_slope"], row["stored_offset"], "0.45", "stored"),
            (axes[1], row["refit_slope"], row["refit_offset"], "C0", "refit"),
        ):
            if not np.isfinite(slope):
                ax.set_title(f"{subject}: {label} unavailable")
                continue
            pred = beh * float(slope) + float(offset)
            resid, _ = nearest(pred, neural)
            ax.plot(beh, resid * 1e3, ".", ms=3, color=color)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_ylabel("residual (ms)")
            ax.set_title(
                f"{subject} {label}: slope={float(slope):.7f}  "
                f"median={np.nanmedian(np.abs(resid))*1e3:.1f} ms"
            )
        axes[1].set_xlabel("behaviour pulse (s)")
        fig.savefig(out_dir / f"{subject}_01_unclipped_residuals.png", dpi=120)
        plt.close(fig)


def plot_matched_residuals(subjects: list[str], summary: pd.DataFrame, out_dir: Path):
    for subject in subjects:
        row = subject_row(summary, subject)
        beh, neural = load_pulses(subject)
        if beh.size == 0 or neural.size == 0 or not np.isfinite(row["stored_slope"]):
            continue
        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        for slope, offset, color, label in (
            (row["stored_slope"], row["stored_offset"], "0.45", "stored"),
            (row["refit_slope"], row["refit_offset"], "C0", "refit"),
        ):
            if not np.isfinite(slope):
                continue
            keep, _pred, resid, _chosen = unique_matches(beh, neural, float(slope), float(offset))
            if keep.size == 0:
                continue
            ax.plot(beh[keep], resid[keep] * 1e3, ".", ms=4, color=color, label=label)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("behaviour pulse (s)")
        ax.set_ylabel("matched residual (ms)")
        ax.set_title(f"{subject}: uniquely matched pulses only (tol 50 ms)")
        ax.legend()
        fig.savefig(out_dir / f"{subject}_02_matched_residuals.png", dpi=120)
        plt.close(fig)


def plot_raw_overlays(subjects: list[str], summary: pd.DataFrame, out_dir: Path, audit):
    for subject in subjects:
        row = subject_row(summary, subject)
        beh, neural = load_pulses(subject)
        if beh.size < 3 or neural.size == 0:
            continue
        times, signal, note = load_sync_signal(audit, subject, row)
        idxs = [0, beh.size // 2, beh.size - 1]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
        for ax, ix in zip(axes, idxs):
            stored_pred = float(beh[ix] * row["stored_slope"] + row["stored_offset"])
            refit_pred = (
                float(beh[ix] * row["refit_slope"] + row["refit_offset"])
                if np.isfinite(row["refit_slope"])
                else np.nan
            )
            marks = [t for t in (stored_pred, refit_pred) if np.isfinite(t)]
            # Always include the nearest recorded pulse to each prediction.
            for mark in list(marks):
                _, chosen = nearest(np.asarray([mark]), neural)
                marks.append(float(neural[int(chosen[0])]))
            center = float(np.mean(marks))
            half = max(0.8, 0.55 * (max(marks) - min(marks)) + 0.25)
            lo, hi = center - half, center + half
            if signal is not None and times is not None:
                mask = (times >= lo) & (times <= hi)
                if mask.any():
                    ax.plot(times[mask], signal[mask], color="0.25", lw=0.7)
                ax.set_ylabel("photodiode")
            else:
                ax.set_ylim(0, 1.25)
                ax.set_ylabel("TTL")
            for t in neural:
                if lo <= t <= hi:
                    ax.axvline(t, color="C2", lw=1.1, alpha=0.8)
            ax.axvline(stored_pred, color="0.2", ls="--", lw=1.6, label="stored pred")
            if np.isfinite(refit_pred):
                ax.axvline(refit_pred, color="C0", ls="-", lw=1.6, label="refit pred")
            ax.set_xlim(lo, hi)
            ax.set_xlabel("recording time (s)")
            gap = abs(stored_pred - refit_pred) * 1e3 if np.isfinite(refit_pred) else np.nan
            ax.set_title(f"pulse {ix}  |stored−refit|={gap:.0f} ms")
        axes[0].legend(fontsize=8, loc="upper right")
        fig.suptitle(f"{subject}: predictions on {note} (green = recorded pulses)", fontsize=11)
        fig.savefig(out_dir / f"{subject}_03_raw_overlay.png", dpi=130)
        plt.close(fig)


def plot_epoch_to_pulse(subjects: list[str], summary: pd.DataFrame, out_dir: Path, audit):
    for subject in subjects:
        row = subject_row(summary, subject)
        _beh, neural = load_pulses(subject)
        if neural.size == 0:
            continue
        event_t, meta = epoch_event_times(audit, subject, "cue_on")
        if event_t is None:
            continue
        resid, _ = nearest(event_t, neural)
        fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), constrained_layout=True)
        axes[0].plot(np.arange(len(event_t)), resid * 1e3, ".", ms=4, color="0.35")
        axes[0].axhline(0, color="k", lw=0.6)
        axes[0].set_ylabel("epoch − nearest pulse (ms)")
        axes[0].set_title(
            f"{subject} saved cue_on epochs vs nearest sync pulse\n"
            f"median |err|={np.nanmedian(np.abs(resid))*1e3:.1f} ms  "
            f"first/last={resid[0]*1e3:.1f}/{resid[-1]*1e3:.1f} ms"
        )
        # If behaviour metadata exists, also show stored prediction vs epoch time.
        if meta is not None and np.isfinite(meta).sum() >= 5:
            finite = np.isfinite(meta)
            n = int(min(finite.sum(), event_t.size))
            beh = meta[finite][:n]
            pred = beh * float(row["stored_slope"]) + float(row["stored_offset"])
            axes[1].plot(np.arange(n), (event_t[:n] - pred) * 1e3, ".", ms=4, color="C3")
            axes[1].axhline(0, color="k", lw=0.6)
            axes[1].set_ylabel("epoch − stored prediction (ms)")
            axes[1].set_title("saved epoch times already follow the stored line (should be ~0)")
        else:
            axes[1].axis("off")
        axes[-1].set_xlabel("epoch index")
        fig.savefig(out_dir / f"{subject}_04_epoch_vs_pulse.png", dpi=120)
        plt.close(fig)


def plot_clock_scatter(subjects: list[str], summary: pd.DataFrame, out_dir: Path):
    for subject in subjects:
        row = subject_row(summary, subject)
        beh, neural = load_pulses(subject)
        if beh.size == 0 or neural.size == 0:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
        for ax, slope, offset, title in (
            (axes[0], row["stored_slope"], row["stored_offset"], "stored"),
            (axes[1], row["refit_slope"], row["refit_offset"], "refit"),
        ):
            if not np.isfinite(slope):
                ax.set_title(f"{title}: n/a")
                continue
            pred = beh * float(slope) + float(offset)
            _resid, chosen = nearest(pred, neural)
            nearest_t = neural[chosen]
            ax.plot(pred, nearest_t, ".", ms=3, color="0.35")
            lo = float(min(pred.min(), nearest_t.min()))
            hi = float(max(pred.max(), nearest_t.max()))
            ax.plot([lo, hi], [lo, hi], "r-", lw=0.8)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("predicted neural time (s)")
            ax.set_ylabel("nearest pulse (s)")
            ax.set_title(f"{subject} {title}")
        fig.savefig(out_dir / f"{subject}_05_clock_scatter.png", dpi=120)
        plt.close(fig)


def plot_group_small_multiples(summary: pd.DataFrame, out_dir: Path):
    groups = [
        ("reference_stored_matches", REFERENCE),
        ("disagree_large_shift", DISAGREE),
        ("borderline", BORDERLINE),
    ]
    for name, subjects in groups:
        n = len(subjects)
        fig, axes = plt.subplots(n, 1, figsize=(9, 2.2 * n), sharex=False, constrained_layout=True)
        if n == 1:
            axes = [axes]
        for ax, subject in zip(axes, subjects):
            row = subject_row(summary, subject)
            beh, neural = load_pulses(subject)
            if beh.size == 0 or neural.size == 0:
                ax.set_title(f"{subject}: no pulses")
                continue
            pred = beh * float(row["stored_slope"]) + float(row["stored_offset"])
            resid, _ = nearest(pred, neural)
            ax.plot(beh, resid * 1e3, ".", ms=2.5, color="0.35")
            if np.isfinite(row["refit_slope"]):
                pred_r = beh * float(row["refit_slope"]) + float(row["refit_offset"])
                resid_r, _ = nearest(pred_r, neural)
                ax.plot(beh, resid_r * 1e3, ".", ms=2.0, color="C0", alpha=0.7)
            ax.axhline(0, color="k", lw=0.5)
            # Autoscale with a soft cap so reference and huge-drift subjects remain readable.
            span = np.nanpercentile(np.abs(resid[np.isfinite(resid)]), 98) * 1e3 if np.isfinite(resid).any() else 50
            ylim = max(80.0, min(5000.0, 1.4 * span))
            ax.set_ylim(-ylim, ylim)
            ax.set_ylabel("ms")
            shift = row["refit_minus_stored_last_ms"]
            ax.set_title(
                f"{subject}  stored drift={row['stored_inlier_drift_ms']:.1f} ms  "
                f"last-trial shift vs refit={shift:.1f} ms"
            )
        axes[-1].set_xlabel("behaviour pulse (s)")
        fig.suptitle(f"{name}: grey=stored, blue=refit (unclipped per-panel scale)", fontsize=11)
        fig.savefig(out_dir / f"00_group_{name}.png", dpi=130)
        plt.close(fig)


def plot_gallery_index(out_dir: Path):
    lines = [
        "# Day 1 sync evidence plots",
        "",
        "Grey = stored slope/offset. Blue = pulse-matched refit. Green = recorded sync pulses.",
        "These plots are meant to be read against the raw signal, not the tables.",
        "",
        "## Start here",
        "",
        "1. `00_group_reference_stored_matches.png` — flat residuals when the stored line is good.",
        "2. `00_group_disagree_large_shift.png` — ramps when it is not.",
        "3. Per subject, open `_03_raw_overlay.png` (predictions on the photodiode/TTL).",
        "4. Then `_04_epoch_vs_pulse.png` (whether saved Day 1 epochs sit on the pulses).",
        "",
        "## Subjects",
        "",
    ]
    for subject in FOCUS:
        lines.append(f"### {subject}")
        lines.append("")
        for stub, label in (
            ("01_unclipped_residuals", "Unclipped residuals"),
            ("02_matched_residuals", "Matched-only residuals"),
            ("03_raw_overlay", "Predictions on raw sync"),
            ("04_epoch_vs_pulse", "Saved epochs vs nearest pulse"),
            ("05_clock_scatter", "Predicted vs nearest pulse"),
        ):
            path = out_dir / f"{subject}_{stub}.png"
            if path.exists():
                lines.append(f"- {label}: `{path.name}`")
        lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")


def main():
    import mne

    mne.set_log_level("ERROR")
    audit = _load_audit()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(AUDIT / "phase0_summary.csv")
    subjects = [s for s in FOCUS if s in set(summary["subject"])]
    print("group small multiples", flush=True)
    plot_group_small_multiples(summary, OUT)
    print("unclipped residuals", flush=True)
    plot_unclipped_residuals(subjects, summary, OUT)
    print("matched residuals", flush=True)
    plot_matched_residuals(subjects, summary, OUT)
    print("raw overlays", flush=True)
    plot_raw_overlays(subjects, summary, OUT, audit)
    print("epoch vs pulse", flush=True)
    plot_epoch_to_pulse(subjects, summary, OUT, audit)
    print("clock scatter", flush=True)
    plot_clock_scatter(subjects, summary, OUT)
    plot_gallery_index(OUT)
    print(f"wrote plots under {OUT}")


if __name__ == "__main__":
    main()
