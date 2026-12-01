"""Re-run MSSM Day2 bipolar prep and verify legacy montage match.

NOTE (Batch 5 hygiene pass): `build_basic_pipeline_config(..., ephys_analyses_root=...)`
below no longer matches the library API. The `ephys_analyses_root` EMU lab-drive
path resolver was removed from `LFPAnalysis.builders` in Batch 3; this script was
intentionally left untouched (it is untracked / personal), but calling `main()` as
written will raise `TypeError: build_basic_pipeline_config() got an unexpected
keyword argument 'ephys_analyses_root'`. To fix, pass the generic
`bad_channels_path=` / `canonical_channels_path=` kwargs directly (pointing at the
specific files this script used to resolve under `ephys_analyses_root`) instead.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from LFPAnalysis import (
    build_basic_pipeline_config,
    build_event_locked_pipeline_config,
    load_precomputed_sync,
    run_pipeline,
)


def resolve_mssm_electrode_path(anat_dir: Path, subject: str) -> Path:
    for suffix in (".xlsx", ".csv"):
        candidate = anat_dir / f"{subject}_labels{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No MSSM electrode file for {subject} under {anat_dir}")


def resolve_beh_path(subject: str) -> Path:
    candidates = [
        Path(f"/Volumes/T7 Shield/scratch/MemoryBandit/Salma/behav/memory_df_{subject}_Day2.csv"),
        Path(f"/Volumes/T7 Shield/scratch/MemoryBandit/Salma/memory_df_{subject}_Day2.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"No behavior file for {subject}: {candidates}")


def verify_legacy_match(subject: str, ch_names: list[str], bp_csv: Path, legacy_path: Path) -> dict:
    legacy = pd.read_csv(legacy_path)
    legacy_labels = [str(v) for v in legacy["label"].tolist()]
    bp = pd.read_csv(bp_csv)
    bp_labels = [str(v) for v in bp["label"].tolist()]

    return {
        "subject": subject,
        "legacy_n": len(legacy_labels),
        "referenced_n": len(ch_names),
        "csv_n": len(bp_labels),
        "ch_vs_legacy_order": ch_names == legacy_labels,
        "csv_vs_legacy_order": bp_labels == legacy_labels,
        "ch_vs_csv_order": ch_names == bp_labels,
        "legacy_only": sorted(set(legacy_labels) - set(ch_names)),
        "new_only": sorted(set(ch_names) - set(legacy_labels)),
        "legacy_labels": legacy_labels,
        "ch_names": ch_names,
    }


def main() -> None:
    data_directory = Path("/Volumes/T7 Shield/projects/guLab/Salman/EMU")
    ephys_analyses_root = Path("/Volumes/T7 Shield/projects/guLab/Salman/EphysAnalyses")
    slopes_path = data_directory / "slopes.json"
    offsets_path = data_directory / "offsets.json"
    ms_subjects = [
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
    ]

    results: list[dict] = []

    for subject in ms_subjects:
        data_path = data_directory / subject / "neural" / "Day2" / "lfp_data.fif"
        anat_dir = data_directory / subject / "anat"
        electrode_path = resolve_mssm_electrode_path(anat_dir, subject)
        print(f"\n=== {subject} ===")
        print(f"electrode_path={electrode_path}")

        config = build_basic_pipeline_config(
            data_path,
            file_format="mne",
            reference_method="bipolar",
            electrode_path=electrode_path,
            ephys_analyses_root=ephys_analyses_root,
        )
        print(f"canonical_channels_path={config.reference.canonical_channels_path}")
        print(f"bad_channels_path={config.reference.bad_channels_path}")

        result = run_pipeline(config)
        ch_names = list(result.referenced.ch_names)
        print(f"Bipolar channels: {len(ch_names)}")
        print(f"First 5: {ch_names[:5]}")

        save_path = data_directory / subject / "neural" / "Day2" / "lfp_data_bp.fif"
        result.referenced.save(save_path, overwrite=True)
        bp_csv = anat_dir / f"{subject}_labels_bp.csv"
        result.electrode_df.to_csv(bp_csv, index=False)

        legacy_path = ephys_analyses_root / subject / "Day1_reref_elec_df"
        check = verify_legacy_match(subject, ch_names, bp_csv, legacy_path)
        results.append(check)
        status = "PASS" if check["ch_vs_legacy_order"] and check["csv_vs_legacy_order"] else "FAIL"
        print(f"{status}: legacy={check['legacy_n']} referenced={check['referenced_n']} csv={check['csv_n']}")
        if status == "FAIL":
            print(f"  legacy_only ({len(check['legacy_only'])}): {check['legacy_only'][:10]}")
            print(f"  new_only ({len(check['new_only'])}): {check['new_only'][:10]}")

        slope, offset = load_precomputed_sync(slopes_path, offsets_path, subject, "Day2")
        print(f"sync: slope={slope:.6f}, offset={offset:.3f}")

        beh = pd.read_csv(resolve_beh_path(subject))
        beh = beh.dropna(subset=["cue_on", "baseline_start_mem"]).reset_index(drop=True)

        cue_cfg = build_event_locked_pipeline_config(
            save_path,
            file_format="mne",
            event_name="cue_on",
            event_times=beh["cue_on"].tolist(),
            baseline_mode="none",
            tmin=0.0,
            tmax=1.0,
            buffer_s=1.0,
            slope=slope,
            offset=offset,
            metadata={"reward": beh["reward"].tolist(), "rpe": beh["rpe"].tolist()},
        )
        cue_epochs_result = run_pipeline(cue_cfg)

        baseline_cfg = build_event_locked_pipeline_config(
            save_path,
            file_format="mne",
            event_name="baseline_start_mem",
            event_times=beh["baseline_start_mem"].tolist(),
            baseline_mode="none",
            tmin=0.0,
            tmax=0.75,
            buffer_s=1.0,
            slope=slope,
            offset=offset,
            metadata={"reward": beh["reward"].tolist(), "rpe": beh["rpe"].tolist()},
        )
        baseline_epochs_result = run_pipeline(baseline_cfg)

        cue_epochs_result.epochs.save(
            data_directory / subject / "neural" / "Day2" / f"{subject}_cue_on-epo.fif",
            overwrite=True,
        )
        baseline_epochs_result.epochs.save(
            data_directory / subject / "neural" / "Day2" / f"{subject}_baseline_start_mem-epo.fif",
            overwrite=True,
        )
        print(
            f"epochs: cue_on={len(cue_epochs_result.epochs)}, "
            f"baseline={len(baseline_epochs_result.epochs)}"
        )

    print("\n=== SUMMARY ===")
    for row in results:
        ok = row["ch_vs_legacy_order"] and row["csv_vs_legacy_order"]
        print(
            f"{row['subject']}: {'OK' if ok else 'MISMATCH'} "
            f"(legacy={row['legacy_n']}, referenced={row['referenced_n']}, csv={row['csv_n']})"
        )

    ms026 = next(r for r in results if r["subject"] == "MS026")
    print("\n=== MS026 DETAIL ===")
    print(f"channel count: {ms026['referenced_n']}")
    print("first 10 channels:", ms026["ch_names"][:10])
    print("last 10 channels:", ms026["ch_names"][-10:])
    if not ms026["ch_vs_legacy_order"]:
        for i, (a, b) in enumerate(zip(ms026["ch_names"], ms026["legacy_labels"])):
            if a != b:
                print(f"first order mismatch at index {i}: new={a!r} legacy={b!r}")
                break

    if not all(r["ch_vs_legacy_order"] and r["csv_vs_legacy_order"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
