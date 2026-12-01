"""Convenience constructors for prep, analysis, and pipeline configs."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

from .config import (
    AnalysisConfig,
    ArtifactConfig,
    BaselineConfig,
    ElectrodeConfig,
    EpochConfig,
    LoadConfig,
    PipelineConfig,
    PrepConfig,
    ReferenceConfig,
    SpectralConfig,
    SyncConfig,
    TfrConfig,
)
from .exceptions import ConfigurationError

PathLike = str | Path


def _normalize_methods(methods: Iterable[str] | None, default: list[str]) -> list[str]:
    if methods is None:
        return default
    normalized = [str(method).strip() for method in methods if str(method).strip()]
    return normalized or default


def _resolve_epoch_sync(
    *,
    epoch_enabled: bool,
    slope: float | None,
    offset: float | None,
    events_in_neural_time: bool,
) -> tuple[float | None, float | None]:
    """Require real sync params whenever epoching is enabled.

    Identity (1.0, 0.0) is allowed only via ``events_in_neural_time=True``.
    """
    if not epoch_enabled:
        return slope, offset
    if events_in_neural_time:
        return 1.0, 0.0
    if slope is None or offset is None:
        raise ConfigurationError(
            "Event-locked epoching requires behavioral-to-neural sync. "
            "Pass slope=... and offset=... from photodiode/TTL synchronization "
            "(or load_precomputed_sync(...)), or set events_in_neural_time=True "
            "only if event_times are already in neural recording seconds."
        )
    return float(slope), float(offset)


def build_prep_config(
    path: PathLike,
    *,
    file_format: str = "mne",
    reference_method: str = "none",
    electrode_path: PathLike | None = None,
    electrode_site: str = "MSSM",
    artifact_methods: Iterable[str] | None = None,
    resample_sfreq: float | None | str = "auto",
    notch_freqs: tuple[float, ...] | None = (60.0, 120.0, 180.0, 240.0),
    check_bad_channels: bool = False,
    include_micros: bool = False,
    preload: bool = False,
    event_name: str | None = None,
    event_times: list[float] | None = None,
    tmin: float = -0.5,
    tmax: float = 1.5,
    slope: float | None = None,
    offset: float | None = None,
    events_in_neural_time: bool = False,
    buffer_s: float = 1.0,
    sync: SyncConfig | None = None,
    metadata: dict | None = None,
    baseline_event_times: list[float] | None = None,
    baseline_window: tuple[float, float] | None = None,
    bad_channels: list[str] | None = None,
    bad_channels_path: PathLike | None = None,
    canonical_channels_path: PathLike | None = None,
) -> PrepConfig:
    """Build a prep-spine configuration (raw → Epochs handoff).

    When ``baseline_event_times`` is provided, prep also extracts baseline
    epochs locked to those times. ``baseline_window`` then becomes the
    ``(baseline_tmin, baseline_tmax)`` window relative to each baseline event.

    When epoching is enabled, pass ``slope``/``offset`` from sync, or set
    ``events_in_neural_time=True`` if times are already in neural seconds.
    """
    epoch_enabled = bool(event_name and event_times)
    resolved_slope, resolved_offset = _resolve_epoch_sync(
        epoch_enabled=epoch_enabled,
        slope=slope,
        offset=offset,
        events_in_neural_time=events_in_neural_time,
    )
    baseline_tmin = None
    baseline_tmax = None
    if baseline_event_times is not None:
        if not event_times:
            raise ConfigurationError(
                "baseline_event_times requires event_times (task events) to be set."
            )
        if len(baseline_event_times) != len(event_times):
            raise ConfigurationError(
                "baseline_event_times must have the same length as event_times."
            )
        if baseline_window is None:
            raise ConfigurationError(
                "baseline_window is required when baseline_event_times is set."
            )
        baseline_tmin, baseline_tmax = float(baseline_window[0]), float(baseline_window[1])
    return PrepConfig(
        load=LoadConfig(
            path=path,
            file_format=file_format,
            preload=preload,
            resample_sfreq=resample_sfreq,
            notch_freqs=notch_freqs,
            check_bad_channels=check_bad_channels,
            include_micros=include_micros,
            site=electrode_site,
            electrode_path=electrode_path,
        ),
        reference=ReferenceConfig(
            method=reference_method,
            electrode_path=electrode_path,
            site=electrode_site,
            bad_channels=bad_channels,
            bad_channels_path=bad_channels_path,
            canonical_channels_path=canonical_channels_path,
        ),
        artifact=ArtifactConfig(methods=_normalize_methods(artifact_methods, ["none"])),
        sync=sync if sync is not None else SyncConfig(),
        electrode=ElectrodeConfig(path=electrode_path, site=electrode_site),
        epoch=EpochConfig(
            enabled=epoch_enabled,
            event_name=event_name or "task_event",
            event_times=event_times or [],
            slope=resolved_slope,
            offset=resolved_offset,
            tmin=tmin,
            tmax=tmax,
            buffer_s=buffer_s,
            metadata=metadata,
            baseline_event_times=baseline_event_times,
            baseline_tmin=baseline_tmin,
            baseline_tmax=baseline_tmax,
        ),
    )


def build_analysis_config(
    *,
    baseline_mode: str = "none",
    baseline_window: tuple[float, float] | None = None,
    spectral_method: str = "none",
    fmin: float = 1.0,
    fmax: float = 150.0,
    fooof_range: tuple[float, float] = (1.0, 40.0),
    tfr_method: str = "none",
    tfr_freqs: list[float] | None = None,
    tfr_n_cycles: float = 7.0,
    tfr_crop_tmin: float | None = None,
    tfr_crop_tmax: float | None = None,
    baseline_crop_tmin: float | None = None,
    baseline_crop_tmax: float | None = None,
) -> AnalysisConfig:
    """Build an analysis-spine configuration (Epochs → features)."""
    if baseline_mode != "none" or baseline_window is not None:
        warnings.warn(
            "build_analysis_config baseline args now control TFR baseline only; "
            "voltage baselining in run_analysis is deprecated.",
            DeprecationWarning,
            stacklevel=2,
        )
    if spectral_method not in {"none", "psd", "fooof"}:
        raise ConfigurationError(
            "build_analysis_config supports spectral methods: none, psd, fooof."
        )
    if tfr_method not in {"none", "morlet"}:
        raise ConfigurationError("build_analysis_config supports tfr methods: none, morlet.")
    spectral_enabled = spectral_method != "none"
    tfr_enabled = tfr_method != "none"
    return AnalysisConfig(
        baseline=BaselineConfig(mode="none", enabled=False, baseline_window=None),
        spectral=SpectralConfig(
            enabled=spectral_enabled,
            method=spectral_method if spectral_enabled else "none",
            fmin=fmin,
            fmax=fmax,
            fooof_range=fooof_range,
        ),
        tfr=TfrConfig(
            enabled=tfr_enabled,
            method=tfr_method if tfr_enabled else "none",
            freqs=tfr_freqs,
            n_cycles=tfr_n_cycles,
            baseline_mode=baseline_mode,
            apply_baseline=baseline_mode != "none",
            crop_tmin=tfr_crop_tmin,
            crop_tmax=tfr_crop_tmax,
            baseline_crop_tmin=baseline_crop_tmin,
            baseline_crop_tmax=baseline_crop_tmax,
        ),
    )


def build_basic_pipeline_config(
    path: PathLike,
    *,
    file_format: str = "mne",
    reference_method: str = "none",
    electrode_path: PathLike | None = None,
    electrode_site: str = "MSSM",
    artifact_methods: Iterable[str] | None = None,
    resample_sfreq: float | None | str = "auto",
    notch_freqs: tuple[float, ...] | None = (60.0, 120.0, 180.0, 240.0),
    check_bad_channels: bool = False,
    include_micros: bool = False,
    preload: bool = False,
    bad_channels: list[str] | None = None,
    bad_channels_path: PathLike | None = None,
    canonical_channels_path: PathLike | None = None,
) -> PipelineConfig:
    """Build the simplest valid pipeline configuration for first-time users."""
    return PipelineConfig(
        load=LoadConfig(
            path=path,
            file_format=file_format,
            preload=preload,
            resample_sfreq=resample_sfreq,
            notch_freqs=notch_freqs,
            check_bad_channels=check_bad_channels,
            include_micros=include_micros,
            site=electrode_site,
            electrode_path=electrode_path,
        ),
        reference=ReferenceConfig(
            method=reference_method,
            electrode_path=electrode_path,
            site=electrode_site,
            bad_channels=bad_channels,
            bad_channels_path=bad_channels_path,
            canonical_channels_path=canonical_channels_path,
        ),
        artifact=ArtifactConfig(methods=_normalize_methods(artifact_methods, ["none"])),
        baseline=BaselineConfig(mode="none", enabled=False),
        epoch=EpochConfig(enabled=False),
        spectral=SpectralConfig(enabled=False, method="none"),
        electrode=ElectrodeConfig(path=electrode_path, site=electrode_site),
    )


def build_event_locked_pipeline_config(
    path: PathLike,
    *,
    event_name: str,
    event_times: list[float],
    file_format: str = "mne",
    reference_method: str = "none",
    electrode_path: PathLike | None = None,
    electrode_site: str = "MSSM",
    artifact_methods: Iterable[str] | None = None,
    preload: bool = False,
    baseline_mode: str = "zscore",
    baseline_window: tuple[float, float] = (-0.5, 0.0),
    baseline_event_times: list[float] | None = None,
    tmin: float = -0.5,
    tmax: float = 1.5,
    slope: float | None = None,
    offset: float | None = None,
    events_in_neural_time: bool = False,
    metadata: dict | None = None,
    buffer_s: float = 1.0,
    tfr_method: str = "none",
    tfr_freqs: list[float] | None = None,
    tfr_n_cycles: float = 7.0,
    bad_channels: list[str] | None = None,
    bad_channels_path: PathLike | None = None,
    canonical_channels_path: PathLike | None = None,
) -> PipelineConfig:
    """Build a beginner-friendly event-locked pipeline configuration.

    Same-event baselining (default)
        ``baseline_window`` is relative to ``event_name`` / ``event_times`` and
        is applied on the task epochs' time axis.

    Cross-event baselining
        Pass ``baseline_event_times`` (same length as ``event_times``). Then
        ``baseline_window`` is interpreted relative to each baseline event.

    Sync
        Pass ``slope``/``offset`` from photodiode/TTL sync (or
        ``load_precomputed_sync``). Set ``events_in_neural_time=True`` only when
        ``event_times`` are already in neural recording seconds.
    """
    resolved_slope, resolved_offset = _resolve_epoch_sync(
        epoch_enabled=True,
        slope=slope,
        offset=offset,
        events_in_neural_time=events_in_neural_time,
    )
    baseline_tmin = None
    baseline_tmax = None
    if baseline_event_times is not None:
        if len(baseline_event_times) != len(event_times):
            raise ConfigurationError(
                "baseline_event_times must have the same length as event_times."
            )
        baseline_tmin, baseline_tmax = float(baseline_window[0]), float(baseline_window[1])
    return PipelineConfig(
        load=LoadConfig(
            path=path,
            file_format=file_format,
            preload=preload,
            site=electrode_site,
            electrode_path=electrode_path,
        ),
        reference=ReferenceConfig(
            method=reference_method,
            electrode_path=electrode_path,
            site=electrode_site,
            bad_channels=bad_channels,
            bad_channels_path=bad_channels_path,
            canonical_channels_path=canonical_channels_path,
        ),
        artifact=ArtifactConfig(methods=_normalize_methods(artifact_methods, ["misc"])),
        baseline=BaselineConfig(mode="none", enabled=False, baseline_window=None),
        epoch=EpochConfig(
            enabled=True,
            event_name=event_name,
            event_times=event_times,
            slope=resolved_slope,
            offset=resolved_offset,
            tmin=tmin,
            tmax=tmax,
            buffer_s=buffer_s,
            metadata=metadata,
            baseline_event_times=baseline_event_times,
            baseline_tmin=baseline_tmin,
            baseline_tmax=baseline_tmax,
        ),
        spectral=SpectralConfig(enabled=False, method="none"),
        tfr=TfrConfig(
            enabled=tfr_method != "none",
            method=tfr_method if tfr_method != "none" else "none",
            freqs=tfr_freqs,
            n_cycles=tfr_n_cycles,
            baseline_mode=baseline_mode,
            apply_baseline=baseline_mode != "none",
            crop_tmin=tmin,
            crop_tmax=tmax,
        ),
        electrode=ElectrodeConfig(path=electrode_path, site=electrode_site),
    )


def build_spectral_pipeline_config(
    path: PathLike,
    *,
    spectral_method: str = "psd",
    file_format: str = "mne",
    reference_method: str = "none",
    electrode_path: PathLike | None = None,
    artifact_methods: Iterable[str] | None = None,
    preload: bool = False,
    baseline_mode: str = "none",
    baseline_window: tuple[float, float] | None = None,
    event_name: str | None = None,
    event_times: list[float] | None = None,
    tmin: float = -0.5,
    tmax: float = 1.5,
    slope: float | None = None,
    offset: float | None = None,
    events_in_neural_time: bool = False,
    fmin: float = 1.0,
    fmax: float = 150.0,
    fooof_range: tuple[float, float] = (1.0, 40.0),
) -> PipelineConfig:
    """Build a spectral-analysis starter configuration.

    For baseline-only teaching on existing Epochs, prefer ``build_analysis_config``
    + ``run_analysis`` instead of this helper (which always enables spectral).
    """
    epoch_enabled = bool(event_name and event_times)
    resolved_slope, resolved_offset = _resolve_epoch_sync(
        epoch_enabled=epoch_enabled,
        slope=slope,
        offset=offset,
        events_in_neural_time=events_in_neural_time,
    )
    if spectral_method not in {"psd", "fooof"}:
        raise ConfigurationError(
            "build_spectral_pipeline_config supports only the stable spectral methods: psd and fooof. "
            "Use the worked examples for TFR and connectivity preparation."
        )
    if baseline_mode != "none" or baseline_window is not None:
        warnings.warn(
            "build_spectral_pipeline_config baseline args are ignored; "
            "voltage baselining belongs in standalone baseline_lfp or TFR stage.",
            DeprecationWarning,
            stacklevel=2,
        )
    return PipelineConfig(
        load=LoadConfig(path=path, file_format=file_format, preload=preload),
        reference=ReferenceConfig(method=reference_method, electrode_path=electrode_path),
        artifact=ArtifactConfig(methods=_normalize_methods(artifact_methods, ["misc"])),
        baseline=BaselineConfig(mode="none", enabled=False, baseline_window=None),
        epoch=EpochConfig(
            enabled=epoch_enabled,
            event_name=event_name or "task_event",
            event_times=event_times or [],
            slope=resolved_slope,
            offset=resolved_offset,
            tmin=tmin,
            tmax=tmax,
        ),
        spectral=SpectralConfig(
            enabled=True,
            method=spectral_method,
            fmin=fmin,
            fmax=fmax,
            fooof_range=fooof_range,
        ),
        electrode=ElectrodeConfig(path=electrode_path),
    )
