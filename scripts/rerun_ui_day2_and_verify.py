"""Guarded Iowa Day 2 epoch export with hard audit gates.

Never reads slopes.json / offsets.json for Day 2 (those Day2 entries are empty
and would silently inherit Day 1 offsets). Sync is always recomputed from
Events*.nev TTLs relative to the matching LFPx1*.ncs start timestamp.

Writes only under:
  /Volumes/T7 Shield/scratch/MemoryBandit/Salma/neural/Iowa/<subject>/
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Defaults / paths
# ---------------------------------------------------------------------------

EMU_ROOT = Path("/Volumes/T7 Shield/projects/guLab/Salman/EMU/MemoryBandit")
EPHYS_ROOT = Path("/Volumes/T7 Shield/projects/guLab/Salman/EphysAnalyses")
BEHAV_ROOT = Path("/Volumes/T7 Shield/scratch/MemoryBandit/Salma/behav")
OUTPUT_ROOT = Path("/Volumes/T7 Shield/scratch/MemoryBandit/Salma/neural/Iowa")

DEFAULT_SUBJECTS = ["UI001", "UI002", "UI006", "UI007"]

CUE_TMIN, CUE_TMAX = 0.0, 1.0
BASE_TMIN, BASE_TMAX = 0.0, 0.75
BUFFER_S = 1.0
EXPECTED_SFREQ = 500.0

SLOPE_TOL = 1e-3
MIN_R = 0.9999
PULSE_MATCH_TOL_S = 0.002
NEV_NCS_T0_TOL_S = 0.05
NCS_GAP_TOL_S = 0.002
EPOCH_TTL_TOL_S = 0.002
MAX_CUE_BASE_DELTA_S = 1.2


class GateError(RuntimeError):
    """Raised when an audit gate fails for a subject."""


def _is_real(path: Path) -> bool:
    return not path.name.startswith(".")


def _segment_suffix(path: Path) -> str:
    """Return Neuralynx split suffix like '_0002', or '' for unnumbered files."""
    match = re.search(r"(_\d{4})(?:\.|$)", path.name)
    return match.group(1) if match else ""


# ---------------------------------------------------------------------------
# Gate A — behavior
# ---------------------------------------------------------------------------


def gate_behavior(subject: str, behav_csv: Path, psychopy_dir: Path) -> pd.DataFrame:
    beh = pd.read_csv(behav_csv)
    if "participant" not in beh.columns or "test_day" not in beh.columns:
        raise GateError(f"{subject}: behavior CSV missing participant/test_day columns")
    participants = set(map(str, beh["participant"].unique()))
    if participants != {subject}:
        raise GateError(f"{subject}: participant column={participants!r}, expected {{{subject}}}")
    days = set(map(str, beh["test_day"].unique()))
    if days != {"Day2"}:
        raise GateError(f"{subject}: test_day={days!r}, expected {{'Day2'}}")

    for col in ("cue_on", "baseline_start_mem"):
        if col not in beh.columns:
            raise GateError(f"{subject}: missing column {col}")
        if beh[col].isna().any():
            n_nan = int(beh[col].isna().sum())
            raise GateError(
                f"{subject}: {col} has {n_nan} NaN(s). Missing times fail Gate A "
                "(no dropna — a missing time is a hard failure)."
            )

    cue = beh["cue_on"].to_numpy(dtype=float)
    base = beh["baseline_start_mem"].to_numpy(dtype=float)
    if not np.all(np.diff(cue) > 0):
        raise GateError(f"{subject}: cue_on is not strictly increasing")
    if not np.all(np.diff(base) > 0):
        raise GateError(f"{subject}: baseline_start_mem is not strictly increasing")
    delta = cue - base
    if not np.all((delta > 0) & (delta < MAX_CUE_BASE_DELTA_S)):
        raise GateError(
            f"{subject}: cue_on - baseline_start_mem out of (0, {MAX_CUE_BASE_DELTA_S}) s "
            f"(min={delta.min():.3f}, max={delta.max():.3f})"
        )

    psy_csvs = sorted(p for p in psychopy_dir.glob("*.csv") if _is_real(p))
    if not psy_csvs:
        raise GateError(f"{subject}: no PsychoPy CSV under {psychopy_dir}")
    psy = pd.read_csv(psy_csvs[0])
    if "image.started" not in psy.columns:
        raise GateError(f"{subject}: PsychoPy CSV missing image.started ({psy_csvs[0].name})")
    n_images = int(psy["image.started"].notna().sum())
    if n_images != len(beh):
        raise GateError(
            f"{subject}: behavior rows ({len(beh)}) != PsychoPy image.started count ({n_images})"
        )
    return beh.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Gate B — clock identity
# ---------------------------------------------------------------------------


@dataclass
class ClockInfo:
    nev_path: Path
    ncs_path: Path
    ncs_t0: float
    nev_t0: float
    ttl_rel: np.ndarray
    sfreq_ncs: float
    ncs_duration_s: float
    usable_duration_s: float
    fif_duration_s: float
    segment_suffix: str
    partial_record_idx: int | None
    partial_num_valid: int | None


def _load_ncs_records(ncs_path: Path):
    from LFPAnalysis import nlx_utils

    with open(ncs_path, "rb") as fid:
        nlx_utils.read_header(fid)
        records = nlx_utils.read_records(fid, nlx_utils.NCS_RECORD)
    if len(records) == 0:
        raise GateError(f"Empty NCS file: {ncs_path}")
    return records


def gate_clock(subject: str, day2_dir: Path, lfp_fif: Path) -> ClockInfo:
    import mne
    from LFPAnalysis import nlx_utils

    nevs = sorted(p for p in day2_dir.glob("Events*.nev") if _is_real(p))
    if len(nevs) != 1:
        raise GateError(f"{subject}: expected exactly 1 Events*.nev, found {[p.name for p in nevs]}")
    nev_path = nevs[0]

    probes = sorted(
        p
        for p in day2_dir.glob("LFPx1*.ncs")
        if _is_real(p) and p.stem.split("_")[0].lower() == "lfpx1"
    )
    if not probes:
        raise GateError(f"{subject}: no LFPx1*.ncs probe under {day2_dir}")
    ncs_path = probes[0]

    nev_suffix = _segment_suffix(nev_path)
    ncs_suffix = _segment_suffix(ncs_path)
    if nev_suffix != ncs_suffix:
        raise GateError(
            f"{subject}: NEV suffix {nev_suffix!r} != NCS suffix {ncs_suffix!r} "
            f"({nev_path.name} vs {ncs_path.name})"
        )

    records = _load_ncs_records(ncs_path)
    ts = records["TimeStamp"].astype(np.float64) * 1e-6
    sfreq_ncs = float(records["SampleFreq"][0])
    ncs_t0 = float(ts[0])
    expected_dt = 512.0 / sfreq_ncs
    dts = np.diff(ts)
    gap_ix = np.where(np.abs(dts - expected_dt) > NCS_GAP_TOL_S)[0]
    if len(gap_ix):
        examples = [
            (int(i), float(ts[i] - ncs_t0), float(dts[i])) for i in gap_ix[:5]
        ]
        raise GateError(
            f"{subject}: NCS timestamp gaps > {NCS_GAP_TOL_S*1000:.0f} ms at records {examples}"
        )

    n_samp = int(len(records) * 512)
    ncs_duration_s = n_samp / sfreq_ncs
    invalid = np.where(records["NumValidSamples"] != 512)[0]
    if len(invalid) == 0:
        usable_duration_s = ncs_duration_s
        partial_idx = None
        partial_valid = None
    else:
        # Expect only the final record to be partial (Neuralynx trailing record).
        if not (len(invalid) == 1 and int(invalid[0]) == len(records) - 1):
            raise GateError(
                f"{subject}: unexpected invalid NCS records at indices {invalid.tolist()}"
            )
        partial_idx = int(invalid[0])
        partial_valid = int(records["NumValidSamples"][partial_idx])
        usable_duration_s = (partial_idx * 512 + partial_valid) / sfreq_ncs

    raw = mne.io.read_raw_fif(lfp_fif, preload=False, verbose=False)
    fif_duration_s = float(raw.n_times) / float(raw.info["sfreq"])
    sample_tol = 1.0 / float(raw.info["sfreq"])
    if abs(fif_duration_s - ncs_duration_s) > sample_tol:
        raise GateError(
            f"{subject}: fif duration {fif_duration_s:.6f}s != NCS duration "
            f"{ncs_duration_s:.6f}s (tol={sample_tol:.6f}s)"
        )

    nev = nlx_utils.load_nev(str(nev_path))
    nev_records = nev["records"]
    nev_t0 = float(nev_records["TimeStamp"][0]) * 1e-6
    if abs(nev_t0 - ncs_t0) > NEV_NCS_T0_TOL_S:
        raise GateError(
            f"{subject}: |nev_t0 - ncs_t0|={abs(nev_t0 - ncs_t0):.4f}s > {NEV_NCS_T0_TOL_S}s"
        )
    ttl_rel = (
        nev_records["TimeStamp"][nev_records["ttl"] == 1].astype(np.float64) * 1e-6 - ncs_t0
    )
    ttl_rel = np.asarray(ttl_rel, dtype=float)
    if ttl_rel.size == 0:
        raise GateError(f"{subject}: no ttl==1 events in {nev_path.name}")

    return ClockInfo(
        nev_path=nev_path,
        ncs_path=ncs_path,
        ncs_t0=ncs_t0,
        nev_t0=nev_t0,
        ttl_rel=ttl_rel,
        sfreq_ncs=sfreq_ncs,
        ncs_duration_s=ncs_duration_s,
        usable_duration_s=usable_duration_s,
        fif_duration_s=fif_duration_s,
        segment_suffix=ncs_suffix,
        partial_record_idx=partial_idx,
        partial_num_valid=partial_valid,
    )


# ---------------------------------------------------------------------------
# Gate C — sync
# ---------------------------------------------------------------------------


@dataclass
class SyncInfo:
    slope: float
    offset: float
    r_value: float
    median_residual_ms: float
    max_residual_ms: float
    n_beh_pulses: int
    n_ttl: int
    matched_ttl_indices: np.ndarray


def gate_sync(subject: str, beh: pd.DataFrame, ttl_rel: np.ndarray) -> SyncInfo:
    from LFPAnalysis import sync_utils

    beh_pulses = np.sort(
        np.concatenate(
            [
                beh["baseline_start_mem"].to_numpy(dtype=float),
                beh["cue_on"].to_numpy(dtype=float),
            ]
        )
    )
    slope, offset, r_value = sync_utils.synchronize_data_robust(
        beh_ts=beh_pulses,
        neural_ts=ttl_rel,
        window_size=15,
    )
    slope = float(slope)
    offset = float(offset)
    r_value = float(r_value)
    if abs(slope - 1.0) >= SLOPE_TOL:
        raise GateError(f"{subject}: slope={slope:.8f} outside ±{SLOPE_TOL}")
    if r_value <= MIN_R:
        raise GateError(f"{subject}: r={r_value:.8f} <= {MIN_R}")

    pred = beh_pulses * slope + offset
    nn = np.array([int(np.argmin(np.abs(ttl_rel - p))) for p in pred], dtype=int)
    residuals = np.abs(ttl_rel[nn] - pred)
    if residuals.max() >= PULSE_MATCH_TOL_S:
        raise GateError(
            f"{subject}: max pulse residual {residuals.max()*1000:.3f} ms "
            f">= {PULSE_MATCH_TOL_S*1000:.0f} ms"
        )
    if len(set(nn.tolist())) != len(nn):
        raise GateError(f"{subject}: behavior pulses did not match distinct TTLs")
    if not np.all(np.diff(nn) > 0):
        raise GateError(f"{subject}: matched TTL indices are not strictly increasing")

    return SyncInfo(
        slope=slope,
        offset=offset,
        r_value=r_value,
        median_residual_ms=float(np.median(residuals) * 1000.0),
        max_residual_ms=float(np.max(residuals) * 1000.0),
        n_beh_pulses=int(len(beh_pulses)),
        n_ttl=int(len(ttl_rel)),
        matched_ttl_indices=nn,
    )


# ---------------------------------------------------------------------------
# Gate D — bounds
# ---------------------------------------------------------------------------


def gate_bounds(
    subject: str,
    beh: pd.DataFrame,
    sync: SyncInfo,
    usable_duration_s: float,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for name, tmin, tmax in (
        ("cue_on", CUE_TMIN, CUE_TMAX),
        ("baseline_start_mem", BASE_TMIN, BASE_TMAX),
    ):
        t_neural = beh[name].to_numpy(dtype=float) * sync.slope + sync.offset
        starts = t_neural + tmin - BUFFER_S
        ends = t_neural + tmax + BUFFER_S
        oob = (starts < 0) | (ends > usable_duration_s)
        if oob.any():
            raise GateError(
                f"{subject}: {int(oob.sum())} buffered {name} windows outside "
                f"[0, {usable_duration_s:.3f}] s (usable NCS duration)"
            )
        results[name] = {
            "n": int(len(t_neural)),
            "neural_min": float(t_neural.min()),
            "neural_max": float(t_neural.max()),
            "buffered_min": float(starts.min()),
            "buffered_max": float(ends.max()),
            "oob": 0,
        }
    return results


# ---------------------------------------------------------------------------
# Gate E — montage + Day2-only bad pair flagging
# ---------------------------------------------------------------------------


def resolve_ui_electrode_path(anat_dir: Path, subject: str) -> Path:
    from LFPAnalysis.exceptions import ConfigurationError

    candidates: list[Path] = []
    kn_subject = [p for p in sorted(anat_dir.glob(f"*{subject}*_KN.xlsx")) if _is_real(p)]
    kn_any = [p for p in sorted(anat_dir.glob("*_KN.xlsx")) if _is_real(p)]
    candidates.extend(kn_subject or kn_any)
    candidates.extend([p for p in sorted(anat_dir.glob("*_fsparc*.csv")) if _is_real(p)])
    candidates.extend([p for p in sorted(anat_dir.glob("*Connection*Table*.csv")) if _is_real(p)])
    candidates.extend(
        [p for p in sorted(anat_dir.glob("*Electrode*Sites*KN*.xlsx")) if _is_real(p)]
    )
    for suffix in (".xlsx", ".csv"):
        fallback = anat_dir / f"{subject}_labels{suffix}"
        if fallback.exists() and _is_real(fallback):
            candidates.append(fallback)
    seen: set[Path] = set()
    unique = [p for p in candidates if p.exists() and not (p in seen or seen.add(p))]
    if not unique:
        raise ConfigurationError(f"No Iowa electrode localization under {anat_dir}")
    return unique[0]


def flagged_day2_only_pairs(
    canonical_labels: list[str],
    day1_bads: list[str],
    day2_bads: list[str],
) -> list[str]:
    """Return Day1 bipolar labels that include a contact bad only on Day2."""
    day1 = {str(c).lower() for c in day1_bads}
    day2 = {str(c).lower() for c in day2_bads}
    day2_only = day2 - day1
    flagged: list[str] = []
    for label in canonical_labels:
        parts = [p.strip().lower() for p in str(label).split("-")]
        if any(part in day2_only for part in parts):
            flagged.append(str(label))
    return flagged


@dataclass
class MontageInfo:
    electrode_path: Path
    referenced: Any
    electrode_df: pd.DataFrame
    canonical_labels: list[str]
    day1_bads: list[str]
    day2_bads: list[str]
    flagged_pairs: list[str]


def gate_montage(
    subject: str,
    lfp_fif: Path,
    anat_dir: Path,
    day1_raw_fif: Path,
    canonical_path: Path,
) -> MontageInfo:
    import mne
    from LFPAnalysis import build_basic_pipeline_config, run_pipeline

    # Read Day2 bads from the untouched monopolar fif BEFORE Day1 override.
    day2_raw = mne.io.read_raw_fif(lfp_fif, preload=False, verbose=False)
    day2_bads = [str(c) for c in day2_raw.info.get("bads", [])]
    day1_raw = mne.io.read_raw_fif(day1_raw_fif, preload=False, verbose=False)
    day1_bads = [str(c) for c in day1_raw.info.get("bads", [])]

    gt = pd.read_csv(canonical_path)
    if "label" not in gt.columns:
        raise GateError(f"{subject}: {canonical_path} missing 'label' column")
    canonical_labels = [str(v) for v in gt["label"].tolist()]

    electrode_path = resolve_ui_electrode_path(anat_dir, subject)
    config = build_basic_pipeline_config(
        lfp_fif,
        file_format="mne",
        reference_method="bipolar",
        electrode_path=electrode_path,
        electrode_site="UI",
        bad_channels_path=day1_raw_fif,
        canonical_channels_path=canonical_path,
        preload=True,
    )
    result = run_pipeline(config)
    if result.referenced is None:
        raise GateError(f"{subject}: prep produced no referenced Raw")
    if result.referenced._data.dtype != np.dtype("float64"):
        raise GateError(
            f"{subject}: referenced dtype {result.referenced._data.dtype}, expected float64"
        )
    ch_names = list(result.referenced.ch_names)
    elec_labels = [str(v) for v in result.electrode_df["label"].tolist()]
    if ch_names != canonical_labels or elec_labels != canonical_labels:
        raise GateError(
            f"{subject}: bipolar montage != Day1_reref_elec_df "
            f"(n_ref={len(ch_names)}, n_gt={len(canonical_labels)})"
        )

    flagged = flagged_day2_only_pairs(canonical_labels, day1_bads, day2_bads)
    return MontageInfo(
        electrode_path=electrode_path,
        referenced=result.referenced,
        electrode_df=result.electrode_df,
        canonical_labels=canonical_labels,
        day1_bads=day1_bads,
        day2_bads=day2_bads,
        flagged_pairs=flagged,
    )


# ---------------------------------------------------------------------------
# Gate F — epochs
# ---------------------------------------------------------------------------


@dataclass
class EpochBundle:
    cue_epochs: Any
    baseline_epochs: Any
    cue_event_times_neural: np.ndarray
    baseline_event_times_neural: np.ndarray


def _build_metadata(beh: pd.DataFrame) -> dict[str, list]:
    meta: dict[str, list] = {
        "trial_index": list(range(len(beh))),
        "cue_on": beh["cue_on"].astype(float).tolist(),
        "baseline_start_mem": beh["baseline_start_mem"].astype(float).tolist(),
    }
    for col in ("reward", "rpe", "said_old", "correct", "item_status", "rt"):
        if col in beh.columns:
            meta[col] = beh[col].tolist()
    return meta


def _assert_empty_drop_log(epochs, subject: str, event_name: str) -> None:
    drop_log = getattr(epochs, "drop_log", ())
    dropped = [entry for entry in drop_log if entry]
    if dropped:
        raise GateError(
            f"{subject}: {event_name} has {len(dropped)} non-empty drop_log entries"
        )


def _assert_epoch_ttl_alignment(
    subject: str,
    event_name: str,
    epochs,
    ttl_rel: np.ndarray,
    tol_s: float = EPOCH_TTL_TOL_S,
) -> None:
    sfreq = float(epochs.info["sfreq"])
    event_times = epochs.events[:, 0].astype(np.float64) / sfreq
    for ix, t in enumerate(event_times):
        nearest = float(np.min(np.abs(ttl_rel - t)))
        if nearest > tol_s:
            raise GateError(
                f"{subject}: {event_name} epoch {ix} event time {t:.6f}s is "
                f"{nearest*1000:.3f} ms from nearest TTL (tol={tol_s*1000:.0f} ms). "
                "This is the Sep-1 misalignment failure mode."
            )


def audit_epochs(
    subject: str,
    beh: pd.DataFrame,
    cue_epochs,
    baseline_epochs,
    sync: SyncInfo,
    ttl_rel: np.ndarray,
    flagged_pairs: list[str],
    *,
    require_bads_set: bool = False,
) -> dict[str, Any]:
    n_beh = len(beh)
    if len(cue_epochs) != n_beh:
        raise GateError(
            f"{subject}: cue_on epochs {len(cue_epochs)} != behavior rows {n_beh}"
        )
    if len(baseline_epochs) != n_beh:
        raise GateError(
            f"{subject}: baseline_start_mem epochs {len(baseline_epochs)} != "
            f"behavior rows {n_beh}"
        )
    _assert_empty_drop_log(cue_epochs, subject, "cue_on")
    _assert_empty_drop_log(baseline_epochs, subject, "baseline_start_mem")

    if float(cue_epochs.info["sfreq"]) != EXPECTED_SFREQ:
        raise GateError(f"{subject}: cue sfreq={cue_epochs.info['sfreq']}, expected {EXPECTED_SFREQ}")
    if float(baseline_epochs.info["sfreq"]) != EXPECTED_SFREQ:
        raise GateError(
            f"{subject}: baseline sfreq={baseline_epochs.info['sfreq']}, expected {EXPECTED_SFREQ}"
        )
    if (float(cue_epochs.tmin), float(cue_epochs.tmax)) != (-1.0, 2.0):
        raise GateError(
            f"{subject}: cue tmin/tmax={(cue_epochs.tmin, cue_epochs.tmax)}, expected (-1.0, 2.0)"
        )
    if (float(baseline_epochs.tmin), float(baseline_epochs.tmax)) != (-1.0, 1.75):
        raise GateError(
            f"{subject}: baseline tmin/tmax={(baseline_epochs.tmin, baseline_epochs.tmax)}, "
            "expected (-1.0, 1.75)"
        )

    if cue_epochs.get_data(copy=False).dtype != np.dtype("float64"):
        raise GateError(f"{subject}: cue epochs dtype {cue_epochs.get_data(copy=False).dtype}")
    if baseline_epochs.get_data(copy=False).dtype != np.dtype("float64"):
        raise GateError(
            f"{subject}: baseline epochs dtype {baseline_epochs.get_data(copy=False).dtype}"
        )
    if not np.isfinite(cue_epochs.get_data(copy=False)).all():
        raise GateError(f"{subject}: cue epochs contain NaN/inf")
    if not np.isfinite(baseline_epochs.get_data(copy=False)).all():
        raise GateError(f"{subject}: baseline epochs contain NaN/inf")

    _assert_epoch_ttl_alignment(subject, "cue_on", cue_epochs, ttl_rel)
    _assert_epoch_ttl_alignment(subject, "baseline_start_mem", baseline_epochs, ttl_rel)

    sfreq = float(cue_epochs.info["sfreq"])
    cue_t = cue_epochs.events[:, 0].astype(np.float64) / sfreq
    base_t = baseline_epochs.events[:, 0].astype(np.float64) / sfreq
    delta_neural = cue_t - base_t
    delta_beh = (
        beh["cue_on"].to_numpy(dtype=float) - beh["baseline_start_mem"].to_numpy(dtype=float)
    ) * sync.slope
    sample_tol = 1.0 / sfreq + 1e-9
    if np.max(np.abs(delta_neural - delta_beh)) > sample_tol:
        raise GateError(
            f"{subject}: per-trial cue-baseline neural delta != beh*slope "
            f"(max abs err={np.max(np.abs(delta_neural - delta_beh))*1000:.3f} ms)"
        )

    for epochs, name in ((cue_epochs, "cue_on"), (baseline_epochs, "baseline_start_mem")):
        if epochs.metadata is None:
            raise GateError(f"{subject}: {name} epochs missing metadata")
        meta = epochs.metadata
        if len(meta) != n_beh:
            raise GateError(f"{subject}: {name} metadata rows {len(meta)} != {n_beh}")
        for col in ("trial_index", "cue_on", "baseline_start_mem"):
            if col not in meta.columns:
                raise GateError(f"{subject}: {name} metadata missing {col}")
        if not np.array_equal(meta["trial_index"].to_numpy(), np.arange(n_beh)):
            raise GateError(f"{subject}: {name} metadata trial_index out of order")
        if not np.allclose(meta["cue_on"].to_numpy(dtype=float), beh["cue_on"].to_numpy(dtype=float)):
            raise GateError(f"{subject}: {name} metadata cue_on != behavior")
        if not np.allclose(
            meta["baseline_start_mem"].to_numpy(dtype=float),
            beh["baseline_start_mem"].to_numpy(dtype=float),
        ):
            raise GateError(f"{subject}: {name} metadata baseline_start_mem != behavior")

    if require_bads_set:
        for epochs, name in ((cue_epochs, "cue_on"), (baseline_epochs, "baseline_start_mem")):
            bads = [str(c) for c in epochs.info.get("bads", [])]
            if sorted(bads) != sorted(flagged_pairs):
                raise GateError(
                    f"{subject}: {name} info['bads']={bads} != flagged_pairs={flagged_pairs}"
                )

    return {
        "n_cue_epochs": len(cue_epochs),
        "n_baseline_epochs": len(baseline_epochs),
        "n_beh": n_beh,
        "cue_tmin": float(cue_epochs.tmin),
        "cue_tmax": float(cue_epochs.tmax),
        "baseline_tmin": float(baseline_epochs.tmin),
        "baseline_tmax": float(baseline_epochs.tmax),
        "sfreq": float(cue_epochs.info["sfreq"]),
        "n_channels": len(cue_epochs.ch_names),
    }


def make_day2_epochs(
    subject: str,
    referenced,
    beh: pd.DataFrame,
    sync: SyncInfo,
) -> EpochBundle:
    from LFPAnalysis import build_event_locked_pipeline_config, run_pipeline

    metadata = _build_metadata(beh)
    cue_cfg = build_event_locked_pipeline_config(
        referenced,
        file_format="mne",
        event_name="cue_on",
        event_times=beh["cue_on"].tolist(),
        reference_method="none",
        artifact_methods=["none"],
        baseline_mode="none",
        tmin=CUE_TMIN,
        tmax=CUE_TMAX,
        buffer_s=BUFFER_S,
        slope=sync.slope,
        offset=sync.offset,
        metadata=metadata,
        preload=True,
    )
    baseline_cfg = build_event_locked_pipeline_config(
        referenced,
        file_format="mne",
        event_name="baseline_start_mem",
        event_times=beh["baseline_start_mem"].tolist(),
        reference_method="none",
        artifact_methods=["none"],
        baseline_mode="none",
        tmin=BASE_TMIN,
        tmax=BASE_TMAX,
        buffer_s=BUFFER_S,
        slope=sync.slope,
        offset=sync.offset,
        metadata=metadata,
        preload=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cue_result = run_pipeline(cue_cfg)
        baseline_result = run_pipeline(baseline_cfg)
    if cue_result.epochs is None or baseline_result.epochs is None:
        raise GateError(f"{subject}: epoching returned None")
    cue_neural = beh["cue_on"].to_numpy(dtype=float) * sync.slope + sync.offset
    base_neural = (
        beh["baseline_start_mem"].to_numpy(dtype=float) * sync.slope + sync.offset
    )
    return EpochBundle(
        cue_epochs=cue_result.epochs,
        baseline_epochs=baseline_result.epochs,
        cue_event_times_neural=cue_neural,
        baseline_event_times_neural=base_neural,
    )


# ---------------------------------------------------------------------------
# Per-subject orchestration
# ---------------------------------------------------------------------------


@dataclass
class SubjectAudit:
    subject: str
    passed: bool
    error: str = ""
    n_beh: int = 0
    slope: float = float("nan")
    offset: float = float("nan")
    r_value: float = float("nan")
    max_residual_ms: float = float("nan")
    n_ttl: int = 0
    n_cue_epochs: int = 0
    n_baseline_epochs: int = 0
    n_channels: int = 0
    n_flagged_pairs: int = 0
    flagged_pairs: list[str] = field(default_factory=list)
    segment_suffix: str = ""
    usable_duration_s: float = float("nan")
    wrote: bool = False
    outputs: dict[str, str] = field(default_factory=dict)


def process_subject(
    subject: str,
    *,
    dry_run: bool = False,
    overwrite: bool = False,
    emu_root: Path = EMU_ROOT,
    ephys_root: Path = EPHYS_ROOT,
    behav_root: Path = BEHAV_ROOT,
    output_root: Path = OUTPUT_ROOT,
    epoch_subdir: str = "",
) -> SubjectAudit:
    import mne

    audit = SubjectAudit(subject=subject, passed=False)
    try:
        subj_dir = emu_root / subject
        day2_dir = subj_dir / "neural" / "Day2"
        anat_dir = subj_dir / "anat"
        psychopy_dir = subj_dir / "behav" / "Day2"
        lfp_fif = day2_dir / "lfp_data.fif"
        behav_csv = behav_root / f"memory_df_{subject}_Day2.csv"
        day1_raw = ephys_root / subject / "neural" / "Day1" / "raw_ieeg.fif"
        canonical = ephys_root / subject / "Day1_reref_elec_df"
        out_dir = output_root / subject
        if epoch_subdir:
            out_dir = out_dir.joinpath(*Path(epoch_subdir).parts)
        cue_out = out_dir / f"{subject}_cue_on-epo.fif"
        base_out = out_dir / f"{subject}_baseline_start_mem-epo.fif"
        flagged_csv = out_dir / f"{subject}_day2_flagged_channels.csv"

        for path, label in (
            (lfp_fif, "lfp_data.fif"),
            (behav_csv, "behavior CSV"),
            (day1_raw, "Day1 raw_ieeg.fif"),
            (canonical, "Day1_reref_elec_df"),
            (anat_dir, "anat"),
            (psychopy_dir, "PsychoPy Day2"),
        ):
            if not path.exists():
                raise GateError(f"{subject}: missing {label}: {path}")

        if not dry_run and not overwrite and (cue_out.exists() or base_out.exists()):
            raise GateError(
                f"{subject}: outputs already exist under {out_dir}; pass --overwrite"
            )

        print(f"\n=== {subject}: Gate A (behavior) ===")
        beh = gate_behavior(subject, behav_csv, psychopy_dir)
        audit.n_beh = len(beh)
        print(f"  rows={len(beh)}")

        print(f"=== {subject}: Gate B (clock) ===")
        clock = gate_clock(subject, day2_dir, lfp_fif)
        audit.segment_suffix = clock.segment_suffix
        audit.usable_duration_s = clock.usable_duration_s
        audit.n_ttl = int(len(clock.ttl_rel))
        print(
            f"  nev={clock.nev_path.name} ncs={clock.ncs_path.name} "
            f"suffix={clock.segment_suffix!r} fif_dur={clock.fif_duration_s:.3f}s "
            f"usable={clock.usable_duration_s:.3f}s ttl={len(clock.ttl_rel)}"
        )

        print(f"=== {subject}: Gate C (sync) ===")
        sync = gate_sync(subject, beh, clock.ttl_rel)
        audit.slope = sync.slope
        audit.offset = sync.offset
        audit.r_value = sync.r_value
        audit.max_residual_ms = sync.max_residual_ms
        print(
            f"  slope={sync.slope:.8f} offset={sync.offset:.4f} r={sync.r_value:.8f} "
            f"med={sync.median_residual_ms:.3f}ms max={sync.max_residual_ms:.3f}ms"
        )

        print(f"=== {subject}: Gate D (bounds) ===")
        bounds = gate_bounds(subject, beh, sync, clock.usable_duration_s)
        print(
            f"  cue neural=[{bounds['cue_on']['neural_min']:.2f}, "
            f"{bounds['cue_on']['neural_max']:.2f}] "
            f"base neural=[{bounds['baseline_start_mem']['neural_min']:.2f}, "
            f"{bounds['baseline_start_mem']['neural_max']:.2f}]"
        )

        print(f"=== {subject}: Gate E (montage) ===")
        montage = gate_montage(subject, lfp_fif, anat_dir, day1_raw, canonical)
        audit.n_channels = len(montage.canonical_labels)
        audit.n_flagged_pairs = len(montage.flagged_pairs)
        audit.flagged_pairs = list(montage.flagged_pairs)
        print(
            f"  electrode={montage.electrode_path.name} n_bp={len(montage.canonical_labels)} "
            f"flagged_day2_only={len(montage.flagged_pairs)}"
        )
        if montage.flagged_pairs:
            print(f"  flagged: {montage.flagged_pairs}")

        print(f"=== {subject}: Gate F (epochs) ===")
        bundle = make_day2_epochs(subject, montage.referenced, beh, sync)
        for epochs in (bundle.cue_epochs, bundle.baseline_epochs):
            epochs.info["bads"] = list(montage.flagged_pairs)
        epoch_stats = audit_epochs(
            subject,
            beh,
            bundle.cue_epochs,
            bundle.baseline_epochs,
            sync,
            clock.ttl_rel,
            montage.flagged_pairs,
            require_bads_set=True,
        )
        audit.n_cue_epochs = epoch_stats["n_cue_epochs"]
        audit.n_baseline_epochs = epoch_stats["n_baseline_epochs"]
        print(
            f"  cue={epoch_stats['n_cue_epochs']} baseline={epoch_stats['n_baseline_epochs']} "
            f"sfreq={epoch_stats['sfreq']} ch={epoch_stats['n_channels']}"
        )

        if dry_run:
            audit.passed = True
            print(f"=== {subject}: DRY-RUN PASS (no writes) ===")
            return audit

        print(f"=== {subject}: staged write + disk re-audit ===")
        out_dir.mkdir(parents=True, exist_ok=True)
        staging = out_dir / "_staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        staged_cue = staging / cue_out.name
        staged_base = staging / base_out.name
        bundle.cue_epochs.save(staged_cue, overwrite=True)
        bundle.baseline_epochs.save(staged_base, overwrite=True)

        reloaded_cue = mne.read_epochs(staged_cue, preload=True, verbose=False)
        reloaded_base = mne.read_epochs(staged_base, preload=True, verbose=False)
        audit_epochs(
            subject,
            beh,
            reloaded_cue,
            reloaded_base,
            sync,
            clock.ttl_rel,
            montage.flagged_pairs,
            require_bads_set=True,
        )

        shutil.move(str(staged_cue), str(cue_out))
        shutil.move(str(staged_base), str(base_out))
        shutil.rmtree(staging, ignore_errors=True)

        pd.DataFrame(
            {
                "subject": [subject] * len(montage.flagged_pairs),
                "flagged_bipolar_label": montage.flagged_pairs,
                "reason": ["day2_only_bad_contact"] * len(montage.flagged_pairs),
            }
        ).to_csv(flagged_csv, index=False)

        audit.wrote = True
        audit.outputs = {
            "cue_on": str(cue_out),
            "baseline_start_mem": str(base_out),
            "flagged_channels": str(flagged_csv),
        }
        audit.passed = True
        print(f"=== {subject}: PASS — wrote {cue_out.name}, {base_out.name} ===")
        return audit
    except Exception as exc:  # noqa: BLE001 — surface every gate failure in the audit row
        audit.passed = False
        audit.error = f"{type(exc).__name__}: {exc}"
        print(f"=== {subject}: FAIL — {audit.error} ===")
        return audit


def write_audit_csv(audits: list[SubjectAudit], output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "day2_epoch_audit.csv"
    rows = []
    for a in audits:
        row = asdict(a)
        row["flagged_pairs"] = ";".join(a.flagged_pairs)
        row["outputs"] = ";".join(f"{k}={v}" for k, v in a.outputs.items())
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=DEFAULT_SUBJECTS,
        help=f"Subjects to process (default: {DEFAULT_SUBJECTS})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all gates without writing outputs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing epoch files under the output root",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help=f"Root directory for per-subject outputs (default: {OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--epoch-subdir",
        default="",
        help=(
            "Optional path under each subject folder for epoch files "
            "(e.g. 'neural/Day 2' for MemoryBandit_Day2Project)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = Path(args.output_root)
    print(
        f"Iowa Day2 gated export | subjects={args.subjects} "
        f"dry_run={args.dry_run} overwrite={args.overwrite}"
    )
    print(f"OUTPUT_ROOT={output_root}")
    if args.epoch_subdir:
        print(f"EPOCH_SUBDIR={args.epoch_subdir}")
    audits = [
        process_subject(
            subject,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            output_root=output_root,
            epoch_subdir=args.epoch_subdir,
        )
        for subject in args.subjects
    ]
    audit_path = write_audit_csv(audits, output_root)
    print("\n=== AUDIT SUMMARY ===")
    for a in audits:
        status = "PASS" if a.passed else "FAIL"
        print(
            f"{a.subject}: {status} n_beh={a.n_beh} cue={a.n_cue_epochs} "
            f"base={a.n_baseline_epochs} flagged={a.n_flagged_pairs} "
            f"r={a.r_value:.6f} max_res_ms={a.max_residual_ms:.3f}"
            + (f" err={a.error}" if a.error else "")
        )
    print(f"Wrote {audit_path}")
    if not all(a.passed for a in audits):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
