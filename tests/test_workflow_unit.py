"""Unit tests for workflow-layer behavior that does not require full analysis extras."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from LFPAnalysis import ArtifactConfig, BaselineConfig, detect_artifacts
from LFPAnalysis.config import EpochConfig, LoadConfig, ReferenceConfig
from LFPAnalysis.exceptions import ConfigurationError
from LFPAnalysis.mne_compat import ensure_preloaded, get_mne_data_array
from LFPAnalysis.schemas import ARTIFACT_EVENT_COLUMNS
from LFPAnalysis.workflow import (
    baseline_lfp,
    compute_tfr_features,
    derive_referenced_electrode_df,
    load_electrode_metadata,
    load_lfp,
    make_epochs,
    preprocess_lfp,
)


@pytest.mark.unit
def test_detect_artifacts_accepts_custom_mapping():
    dummy = SimpleNamespace(info={"sfreq": 100.0})
    result = detect_artifacts(
        dummy,
        ArtifactConfig(methods=["custom"], custom_detector=lambda data: {"l1": [0.1, 0.3]}),
    )
    assert list(result["custom"].columns) == list(ARTIFACT_EVENT_COLUMNS)
    assert len(result["custom"]) == 2


@pytest.mark.unit
def test_detect_artifacts_accepts_custom_dataframe():
    dummy = SimpleNamespace(info={"sfreq": 100.0})
    dataframe = pd.DataFrame({"event_kind": ["custom"], "channel": ["l1"], "time_seconds": [0.1], "sample_index": [10]})
    result = detect_artifacts(
        dummy,
        ArtifactConfig(methods=["custom"], custom_detector=lambda data: dataframe),
    )
    assert result["custom"].equals(dataframe)


@pytest.mark.unit
def test_baseline_lfp_noop_when_disabled():
    data = object()
    returned, summary = baseline_lfp(data, BaselineConfig(enabled=False))
    assert returned is data
    assert summary.empty


@pytest.mark.unit
def test_detect_artifacts_custom_invalid_return_type():
    dummy = SimpleNamespace(info={"sfreq": 100.0})
    with pytest.raises(ConfigurationError):
        detect_artifacts(
            dummy,
            ArtifactConfig(methods=["custom"], custom_detector=lambda data: ["not", "valid"]),
        )


@pytest.mark.unit
def test_preprocess_requires_electrode_path_for_reference():
    dummy = SimpleNamespace(copy=lambda: dummy)
    with pytest.raises(ConfigurationError):
        preprocess_lfp(dummy, ReferenceConfig(method="bipolar", electrode_path=None))


@pytest.mark.unit
def test_preprocess_rejects_non_copyable_for_reference():
    with pytest.raises(ConfigurationError):
        preprocess_lfp(object(), ReferenceConfig(method="bipolar", electrode_path="x.csv"))


@pytest.mark.unit
def test_load_electrode_metadata_xlsx(tmp_path):
    path = tmp_path / "electrodes.xlsx"
    pd.DataFrame(
        {
            "label": ["l1"],
            "x": [1.0],
            "y": [2.0],
            "z": [3.0],
        }
    ).to_excel(path, index=False)
    dataframe = load_electrode_metadata(path)
    assert list(dataframe["label"]) == ["l1"]


@pytest.mark.unit
def test_load_electrode_metadata_accepts_nmmlabel(tmp_path):
    path = tmp_path / "electrodes.xlsx"
    pd.DataFrame({"NMMlabel": ["l1"], "x": [1.0]}).to_excel(path, index=False)
    dataframe = load_electrode_metadata(path)
    assert list(dataframe["label"]) == ["l1"]


@pytest.mark.unit
def test_load_electrode_metadata_rejects_bad_suffix(tmp_path):
    path = tmp_path / "electrodes.txt"
    path.write_text("nope")
    with pytest.raises(ConfigurationError):
        load_electrode_metadata(path)


@pytest.mark.unit
def test_get_data_array_fallback_without_private_buffer():
    class FakeRaw:
        preload = True
        _data = None

        def get_data(self, copy=False):
            return np.ones((2, 5), dtype=np.float64)

    arr = get_mne_data_array(FakeRaw(), copy=False)
    assert arr.dtype == np.dtype("float64")
    assert arr.shape == (2, 5)


@pytest.mark.unit
def test_get_data_array_typeerror_fallback():
    class FakeRaw:
        preload = True
        _data = None

        def get_data(self):
            return np.ones((1, 4), dtype=np.float64)

    arr = get_mne_data_array(FakeRaw(), copy=True)
    assert arr.dtype == np.dtype("float64")


@pytest.mark.unit
def test_ensure_preloaded_loads_when_preload_false():
    class FakeRaw:
        preload = False
        loaded = False

        def load_data(self):
            self.preload = True
            self.loaded = True

    raw = FakeRaw()
    assert ensure_preloaded(raw) is raw
    assert raw.loaded is True
    assert raw.preload is True


@pytest.mark.unit
def test_make_epochs_requires_event_times():
    dummy = SimpleNamespace(info={"sfreq": 100.0}, copy=lambda: dummy)
    with pytest.raises(ConfigurationError):
        make_epochs(dummy, EpochConfig(enabled=True, event_times=[]))


@pytest.mark.unit
def test_make_epochs_requires_raw_like():
    with pytest.raises(ConfigurationError):
        make_epochs(
            object(),
            EpochConfig(enabled=True, event_times=[1.0], slope=1.0, offset=0.0),
        )


@pytest.mark.unit
def test_baseline_requires_get_data_for_raw_like():
    with pytest.raises(ConfigurationError):
        baseline_lfp(SimpleNamespace(), BaselineConfig(enabled=True, mode="zscore", baseline_window=(0, 1)))


@pytest.mark.unit
def test_derive_referenced_electrode_df_bipolar_midpoint():
    elec = pd.DataFrame(
        {
            "label": ["a1", "a2"],
            "mni_x": [0.0, 10.0],
            "mni_y": [2.0, 6.0],
            "mni_z": [4.0, 8.0],
            "roi": ["ACC", "ACC"],
        }
    )
    derived = derive_referenced_electrode_df(elec, ["a1-a2"], method="bipolar")
    assert list(derived["label"]) == ["a1-a2"]
    assert derived.loc[0, "anode"] == "a1"
    assert derived.loc[0, "cathode"] == "a2"
    assert derived.loc[0, "mni_x"] == pytest.approx(5.0)
    assert derived.loc[0, "mni_y"] == pytest.approx(4.0)
    assert derived.loc[0, "mni_z"] == pytest.approx(6.0)
    assert derived.loc[0, "roi"] == "ACC"


@pytest.mark.unit
def test_derive_referenced_electrode_df_wm_inherits_anode():
    elec = pd.DataFrame({"label": ["g1", "w1"], "mni_x": [1.5, 99.0], "roi": ["GM", "WM"]})
    derived = derive_referenced_electrode_df(elec, ["g1-w1"], method="wm")
    assert derived.loc[0, "mni_x"] == pytest.approx(1.5)
    assert derived.loc[0, "roi"] == "GM"
    assert derived.loc[0, "anode"] == "g1"
    assert derived.loc[0, "cathode"] == "w1"


@pytest.mark.unit
def test_derive_referenced_electrode_df_passthrough_for_name_preserving_methods():
    elec = pd.DataFrame({"label": ["a1", "a2"], "mni_x": [1.0, 2.0]})
    for method in ("none", "car", "car_trimmed"):
        derived = derive_referenced_electrode_df(elec, ["a1", "a2"], method=method)
        assert derived.equals(elec)


@pytest.mark.unit
def test_derive_referenced_electrode_df_raises_on_missing_contact():
    from LFPAnalysis.exceptions import DataContractError

    elec = pd.DataFrame({"label": ["a1"], "mni_x": [1.0]})
    with pytest.raises(DataContractError, match="Could not derive electrode row"):
        derive_referenced_electrode_df(elec, ["a1-a2"], method="bipolar")


@pytest.mark.unit
def test_validate_electrode_df_matches_channels():
    from LFPAnalysis.exceptions import DataContractError
    from LFPAnalysis.workflow import validate_electrode_df_matches_channels

    table = pd.DataFrame({"label": ["a1-a2", "a2-a3"]})
    validate_electrode_df_matches_channels(table, ["a1-a2", "a2-a3"])
    with pytest.raises(DataContractError, match="do not match"):
        validate_electrode_df_matches_channels(table, ["a1-a2"])


@pytest.mark.unit
def test_ui_electrode_load_and_bipolar_derive(tmp_path):
    from LFPAnalysis.config import ElectrodeConfig
    from LFPAnalysis.prep import _load_electrodes

    path = tmp_path / "UI001_KN.xlsx"
    kn_data = pd.DataFrame(
        {
            "Contact": [1, 2, 3],
            "Channel": [12, 13, 14],
            "Array": ["A", "A", "A"],
            "Destrieux": ["Left-Hippocampus", "Left-Amygdala", "Left-Temporal"],
            "mni_x": [1.0, 2.0, 3.0],
            "mni_y": [4.0, 5.0, 6.0],
            "mni_z": [7.0, 8.0, 9.0],
        }
    )
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"notes": ["ignore"]}).to_excel(writer, sheet_name="notes", index=False)
        kn_data.to_excel(writer, sheet_name="localization", index=False)

    electrode_df = _load_electrodes(ElectrodeConfig(path=path, site="UI"))
    assert list(electrode_df["label"]) == ["lfpx12", "lfpx13", "lfpx14"]
    assert electrode_df.loc[0, "salman_region"] == "HPC"
    assert electrode_df.loc[1, "salman_region"] == "AMY"

    derived = derive_referenced_electrode_df(
        electrode_df,
        ["lfpx12-lfpx13", "lfpx13-lfpx14"],
        method="bipolar",
    )
    assert list(derived["label"]) == ["lfpx12-lfpx13", "lfpx13-lfpx14"]
    assert derived.loc[0, "mni_x"] == pytest.approx(1.5)
    assert derived.loc[0, "anode"] == "lfpx12"
    assert derived.loc[0, "cathode"] == "lfpx13"


@pytest.mark.unit
def test_make_epochs_drops_nan_and_none_times_with_metadata(mne_module):
    sfreq = 100.0
    raw = mne_module.io.RawArray(
        np.vstack([np.sin(np.arange(5000) / sfreq)]),
        mne_module.create_info(["l1"], sfreq, ch_types=["seeg"]),
        verbose=False,
    )
    config = EpochConfig(
        enabled=True,
        event_name="ev",
        event_times=[1.0, np.nan, 2.0, "None"],
        tmin=-0.2,
        tmax=0.3,
        slope=1.0,
        offset=0.0,
        metadata={"trial": [10, 20, 30, 40]},
    )
    epochs = make_epochs(raw, config)
    assert len(epochs) == 2
    assert list(epochs.metadata["trial"]) == [10, 30]


@pytest.mark.unit
def test_make_epochs_raises_on_out_of_bounds_events(mne_module):
    from LFPAnalysis.exceptions import DataContractError

    sfreq = 100.0
    raw = mne_module.io.RawArray(
        np.vstack([np.sin(np.arange(500) / sfreq)]),  # 5 seconds
        mne_module.create_info(["l1"], sfreq, ch_types=["seeg"]),
        verbose=False,
    )
    config = EpochConfig(
        enabled=True,
        event_name="cue_on",
        event_times=[1.0, 4.5],  # second event window exceeds raw end
        tmin=-1.0,
        tmax=2.0,
        slope=1.0,
        offset=0.0,
    )
    with pytest.raises(DataContractError, match="Epoch count mismatch"):
        make_epochs(raw, config)


@pytest.mark.unit
def test_load_precomputed_sync_round_trip(tmp_path):
    import pickle

    from LFPAnalysis import load_precomputed_sync
    from LFPAnalysis.exceptions import DataContractError

    slopes = {"MS017": {"Day2": [1.002]}, "UI001": {"Day1": [1.0]}}
    offsets = {"MS017": {"Day2": [-74.9]}, "UI001": {"Day1": [0.0]}}
    slopes_path = tmp_path / "slopes.json"
    offsets_path = tmp_path / "offsets.json"
    slopes_path.write_bytes(pickle.dumps(slopes))
    offsets_path.write_bytes(pickle.dumps(offsets))
    slope, offset = load_precomputed_sync(slopes_path, offsets_path, "MS017", "Day2")
    assert slope == pytest.approx(1.002)
    assert offset == pytest.approx(-74.9)

    all_slopes, all_offsets = load_precomputed_sync(slopes_path, offsets_path)
    assert all_slopes == slopes
    assert all_offsets == offsets

    with pytest.raises(DataContractError, match="both subject and day"):
        load_precomputed_sync(slopes_path, offsets_path, subject="MS017")

    empty = {"UI001": {"Day2": []}}
    empty_path = tmp_path / "empty_slopes.json"
    empty_path.write_bytes(pickle.dumps(empty))
    offsets_path.write_bytes(pickle.dumps({"UI001": {"Day2": []}}))
    with pytest.raises(DataContractError, match="empty"):
        load_precomputed_sync(empty_path, offsets_path, "UI001", "Day2")


@pytest.mark.unit
def test_load_precomputed_sync_day2_inherits_day1(tmp_path):
    import pickle

    from LFPAnalysis import load_precomputed_sync
    from LFPAnalysis.exceptions import DataContractError

    slopes_path = tmp_path / "slopes.json"
    offsets_path = tmp_path / "offsets.json"

    # Empty Day2 lists → inherit Day1.
    slopes_path.write_bytes(
        pickle.dumps({"UI001": {"Day1": [1.01], "Day2": []}})
    )
    offsets_path.write_bytes(
        pickle.dumps({"UI001": {"Day1": [-12.5], "Day2": []}})
    )
    with pytest.warns(UserWarning, match="Day2.*UI001|UI001.*Day2"):
        slope, offset = load_precomputed_sync(slopes_path, offsets_path, "UI001", "Day2")
    assert slope == pytest.approx(1.01)
    assert offset == pytest.approx(-12.5)

    # Missing Day2 keys → inherit Day1.
    slopes_path.write_bytes(pickle.dumps({"UI002": {"Day1": [0.99]}}))
    offsets_path.write_bytes(pickle.dumps({"UI002": {"Day1": [3.0]}}))
    with pytest.warns(UserWarning, match="UI002"):
        slope, offset = load_precomputed_sync(slopes_path, offsets_path, "UI002", "Day2")
    assert slope == pytest.approx(0.99)
    assert offset == pytest.approx(3.0)

    # Empty Day2 with no Day1 still fails.
    slopes_path.write_bytes(pickle.dumps({"UI003": {"Day2": []}}))
    offsets_path.write_bytes(pickle.dumps({"UI003": {"Day2": []}}))
    with pytest.raises(DataContractError, match="empty"):
        load_precomputed_sync(slopes_path, offsets_path, "UI003", "Day2")


@pytest.mark.unit
def test_compute_tfr_features_cross_event_uses_trialwise_baseline(monkeypatch, mne_module):
    sfreq = 50.0
    times = np.arange(0, 20, 1 / sfreq)
    raw = mne_module.io.RawArray(
        np.vstack([np.sin(2 * np.pi * 3 * times)]),
        mne_module.create_info(["l1"], sfreq, ch_types=["seeg"]),
        verbose=False,
    )
    events = np.array([[200, 0, 1], [500, 0, 1]])
    task_epochs = mne_module.Epochs(
        raw.copy(),
        events=events,
        event_id={"task": 1},
        tmin=-0.5,
        tmax=0.5,
        baseline=None,
        preload=True,
        verbose=False,
    )
    baseline_events = events.copy()
    baseline_events[:, 0] = baseline_events[:, 0] + 20
    baseline_epochs = mne_module.Epochs(
        raw.copy(),
        events=baseline_events,
        event_id={"baseline": 1},
        tmin=-0.5,
        tmax=0.5,
        baseline=None,
        preload=True,
        verbose=False,
    )

    import LFPAnalysis.workflow as workflow_mod
    from LFPAnalysis.config import TfrConfig

    calls = {"count": 0}

    def _fake_trialwise(**kwargs):
        calls["count"] += 1
        return kwargs["data"] - np.nanmean(kwargs["baseline_mne"], axis=(0, 3), keepdims=True)

    monkeypatch.setattr(
        workflow_mod.lfp_preprocess_utils,
        "baseline_trialwise_TFR",
        _fake_trialwise,
    )
    monkeypatch.setattr(
        workflow_mod.lfp_preprocess_utils,
        "_nan_mask_tfr_events",
        lambda *a, **k: None,
    )

    tfr = compute_tfr_features(
        task_epochs,
        TfrConfig(enabled=True, method="morlet", freqs=[4, 8], n_cycles=2.0, crop_tmin=-0.2, crop_tmax=0.2),
        baseline_epochs=baseline_epochs,
        artifact_tables={},
    )
    assert tfr["method"] == "morlet"
    assert calls["count"] >= 1
    assert tfr["metadata"]["baseline_mode"].iloc[0] == "trialwise"


@pytest.mark.unit
def test_compute_tfr_features_applies_separate_baseline_crop(monkeypatch, mne_module):
    sfreq = 50.0
    times = np.arange(0, 20, 1 / sfreq)
    raw = mne_module.io.RawArray(
        np.vstack([np.sin(2 * np.pi * 3 * times)]),
        mne_module.create_info(["l1"], sfreq, ch_types=["seeg"]),
        verbose=False,
    )
    events = np.array([[200, 0, 1], [500, 0, 1]])
    task_epochs = mne_module.Epochs(
        raw.copy(),
        events=events,
        event_id={"task": 1},
        tmin=-1.0,
        tmax=2.0,
        baseline=None,
        preload=True,
        verbose=False,
    )
    baseline_epochs = mne_module.Epochs(
        raw.copy(),
        events=events,
        event_id={"baseline": 1},
        tmin=-1.0,
        tmax=1.75,
        baseline=None,
        preload=True,
        verbose=False,
    )

    import LFPAnalysis.workflow as workflow_mod
    from LFPAnalysis.config import TfrConfig

    captured: dict[str, np.ndarray] = {}

    def _fake_trialwise(**kwargs):
        captured["baseline_shape"] = kwargs["baseline_mne"].shape
        return kwargs["data"]

    def _fake_compute_tfr(self, **kwargs):
        tfr_times = np.asarray(self.times, dtype=float)
        data = np.ones((len(self), len(self.ch_names), 2, len(tfr_times)), dtype=float)
        return mne_module.time_frequency.EpochsTFRArray(
            self.info,
            data,
            tfr_times,
            np.asarray([4.0, 8.0]),
        )

    monkeypatch.setattr(mne_module.Epochs, "compute_tfr", _fake_compute_tfr)
    monkeypatch.setattr(
        workflow_mod.lfp_preprocess_utils,
        "baseline_trialwise_TFR",
        _fake_trialwise,
    )
    monkeypatch.setattr(
        workflow_mod.lfp_preprocess_utils,
        "_nan_mask_tfr_events",
        lambda *a, **k: None,
    )

    tfr = compute_tfr_features(
        task_epochs,
        TfrConfig(
            enabled=True,
            method="morlet",
            freqs=[4, 8],
            n_cycles=2.0,
            crop_tmin=0.0,
            crop_tmax=1.0,
            baseline_crop_tmin=0.0,
            baseline_crop_tmax=0.75,
        ),
        baseline_epochs=baseline_epochs,
        artifact_tables={},
    )
    assert tfr["power"].times[0] == pytest.approx(0.0)
    assert tfr["power"].times[-1] == pytest.approx(1.0)
    assert captured["baseline_shape"][-1] == 39
    assert captured["baseline_shape"][-1] < len(tfr["power"].times)


@pytest.mark.unit
def test_load_lfp_applies_clinical_default_notch_and_resample(monkeypatch):
    class FakeRaw:
        def __init__(self):
            self.ch_names = ["a1"]
            self.info = {"line_freq": None, "bads": []}
            self._data = np.ones((1, 10), dtype=np.float32)
            self.preload = True
            self.calls = []

        def get_channel_types(self):
            return ["seeg"]

        def notch_filter(self, freqs):
            self.calls.append(("notch", tuple(freqs)))

        def resample(self, sfreq):
            self.calls.append(("resample", float(sfreq)))

    import LFPAnalysis.workflow as workflow_mod

    fake_raw = FakeRaw()
    fake_mne = SimpleNamespace(io=SimpleNamespace(read_raw_edf=lambda *_args, **_kwargs: fake_raw))
    monkeypatch.setattr(workflow_mod, "_require_mne", lambda: fake_mne)
    monkeypatch.setattr(workflow_mod, "resolve_existing_path", lambda path, field_name=None: Path(path))

    loaded = load_lfp(LoadConfig(path="demo.edf", file_format="edf", preload=True))
    assert loaded is fake_raw
    assert ("notch", (60.0, 120.0, 180.0, 240.0)) in fake_raw.calls
    assert ("resample", 500.0) in fake_raw.calls


@pytest.mark.unit
def test_load_lfp_skips_clinical_resample_when_explicit_none(monkeypatch):
    class FakeRaw:
        def __init__(self):
            self.ch_names = ["a1"]
            self.info = {"line_freq": None, "bads": []}
            self._data = np.ones((1, 10), dtype=np.float32)
            self.preload = True
            self.calls = []

        def get_channel_types(self):
            return ["seeg"]

        def notch_filter(self, freqs):
            self.calls.append(("notch", tuple(freqs)))

        def resample(self, sfreq):
            self.calls.append(("resample", float(sfreq)))

    import LFPAnalysis.workflow as workflow_mod

    fake_raw = FakeRaw()
    fake_mne = SimpleNamespace(io=SimpleNamespace(read_raw_edf=lambda *_args, **_kwargs: fake_raw))
    monkeypatch.setattr(workflow_mod, "_require_mne", lambda: fake_mne)
    monkeypatch.setattr(workflow_mod, "resolve_existing_path", lambda path, field_name=None: Path(path))

    loaded = load_lfp(
        LoadConfig(
            path="demo.edf",
            file_format="edf",
            preload=True,
            resample_sfreq=None,
            notch_freqs=None,
        )
    )
    assert loaded is fake_raw
    assert fake_raw.calls == []
