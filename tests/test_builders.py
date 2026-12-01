"""Tests for beginner-facing builders."""

from __future__ import annotations

import pytest
from LFPAnalysis import (
    build_basic_pipeline_config,
    build_event_locked_pipeline_config,
    build_spectral_pipeline_config,
)
from LFPAnalysis.exceptions import ConfigurationError


@pytest.mark.unit
def test_build_basic_pipeline_config_returns_stable_defaults():
    config = build_basic_pipeline_config("data/sample_ieeg.fif", file_format="mne")
    assert config.load.file_format == "mne"
    assert config.reference.method == "none"
    assert config.epoch.enabled is False
    assert config.spectral.enabled is False


@pytest.mark.unit
def test_build_basic_pipeline_config_passes_electrode_site():
    config = build_basic_pipeline_config(
        "data/sample_ieeg.fif",
        electrode_path="loc.xlsx",
        electrode_site="UI",
    )
    assert config.reference.site == "UI"
    assert config.electrode.site == "UI"


@pytest.mark.unit
def test_build_event_locked_pipeline_config_passes_electrode_site():
    config = build_event_locked_pipeline_config(
        "data/sample_ieeg.fif",
        event_name="demo",
        event_times=[1.0],
        electrode_path="loc.xlsx",
        electrode_site="UI",
        events_in_neural_time=True,
    )
    assert config.reference.site == "UI"
    assert config.electrode.site == "UI"


@pytest.mark.unit
def test_build_event_locked_pipeline_config_enables_epoch_and_baseline():
    config = build_event_locked_pipeline_config(
        "data/sample_ieeg_continuous_rest.fif",
        event_name="demo",
        event_times=[1.0, 2.0],
        events_in_neural_time=True,
    )
    assert config.epoch.enabled is True
    assert config.epoch.event_name == "demo"
    assert config.epoch.tmin == -0.5
    assert config.epoch.tmax == 1.5
    assert config.epoch.slope == 1.0
    assert config.epoch.offset == 0.0
    assert config.load.preload is False
    assert config.epoch.baseline_event_times is None


@pytest.mark.unit
def test_build_event_locked_requires_sync_or_neural_time_flag():
    with pytest.raises(ConfigurationError, match="requires behavioral-to-neural sync"):
        build_event_locked_pipeline_config(
            "data/sample_ieeg.fif",
            event_name="demo",
            event_times=[1.0],
        )


@pytest.mark.unit
def test_build_event_locked_accepts_explicit_slope_offset():
    config = build_event_locked_pipeline_config(
        "data/sample_ieeg.fif",
        event_name="demo",
        event_times=[1.0],
        slope=1.002,
        offset=-74.9,
    )
    assert config.epoch.slope == pytest.approx(1.002)
    assert config.epoch.offset == pytest.approx(-74.9)


@pytest.mark.unit
def test_build_event_locked_cross_event_baseline_plumbing():
    config = build_event_locked_pipeline_config(
        "data/sample_ieeg_bp.fif",
        event_name="recog_time",
        event_times=[1.0, 2.0, 3.0],
        baseline_event_times=[0.2, 1.2, 2.2],
        baseline_window=(-0.4, 0.0),
        events_in_neural_time=True,
    )
    assert config.epoch.baseline_event_times == [0.2, 1.2, 2.2]
    assert config.epoch.baseline_tmin == -0.4
    assert config.epoch.baseline_tmax == 0.0
    assert config.epoch.slope == 1.0
    assert config.epoch.offset == 0.0


@pytest.mark.unit
def test_build_event_locked_rejects_mismatched_baseline_event_times():
    with pytest.raises(ConfigurationError, match="same length"):
        build_event_locked_pipeline_config(
            "data/sample_ieeg_bp.fif",
            event_name="recog_time",
            event_times=[1.0, 2.0],
            baseline_event_times=[0.2],
            events_in_neural_time=True,
        )


@pytest.mark.unit
def test_build_prep_config_cross_event_requires_window():
    from LFPAnalysis import build_prep_config

    with pytest.raises(ConfigurationError, match="baseline_window"):
        build_prep_config(
            "data/sample_ieeg_bp.fif",
            event_name="demo",
            event_times=[1.0, 2.0],
            baseline_event_times=[0.1, 1.1],
            events_in_neural_time=True,
        )


@pytest.mark.unit
def test_builder_tmax_matches_epoch_config_default():
    from LFPAnalysis import build_prep_config, build_spectral_pipeline_config
    from LFPAnalysis.config import EpochConfig

    event_locked = build_event_locked_pipeline_config(
        "data/sample_ieeg_bp.fif",
        event_name="demo",
        event_times=[1.0],
        events_in_neural_time=True,
    )
    prep = build_prep_config(
        "data/sample_ieeg_bp.fif",
        event_name="demo",
        event_times=[1.0],
        events_in_neural_time=True,
    )
    spectral = build_spectral_pipeline_config(
        "data/sample_ieeg_bp.fif",
        event_name="demo",
        event_times=[1.0],
        events_in_neural_time=True,
    )
    assert event_locked.epoch.tmax == EpochConfig().tmax == 1.5
    assert prep.epoch.tmax == 1.5
    assert spectral.epoch.tmax == 1.5


@pytest.mark.unit
def test_builders_expose_preload():
    config = build_basic_pipeline_config("data/sample_ieeg.fif", preload=True)
    assert config.load.preload is True
    event_locked = build_event_locked_pipeline_config(
        "data/sample_ieeg_bp.fif",
        event_name="demo",
        event_times=[1.0],
        preload=True,
        events_in_neural_time=True,
    )
    assert event_locked.load.preload is True


@pytest.mark.unit
def test_build_spectral_pipeline_config_rejects_nonstable_methods():
    with pytest.raises(ConfigurationError):
        build_spectral_pipeline_config("data/sample_ieeg.fif", spectral_method="connectivity")


