import numpy as np
import pandas as pd
from LFPAnalysis import statistics_utils


def test_permutation_regression_zscore_matches_manual_surrogate_stats(monkeypatch):
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 4.0, 8.0],
            "x": [0.0, 1.0, 0.0, 1.0],
        }
    )
    surrogate_ys = iter(
        [
            np.array([8.0, 4.0, 2.0, 1.0]),
            np.array([2.0, 1.0, 8.0, 4.0]),
        ]
    )
    monkeypatch.setattr(
        statistics_utils.np.random,
        "permutation",
        lambda values: next(surrogate_ys),
    )

    results = statistics_utils.permutation_regression_zscore(
        data,
        "y ~ x",
        n_permutations=2,
    ).set_index("predictor")

    y, X = statistics_utils.patsy.dmatrices("y ~ x", data, return_type="dataframe")
    original_params = statistics_utils.OLS(y, X).fit().params.to_numpy()
    surrogate_params = np.vstack(
        [
            statistics_utils.OLS(np.array([8.0, 4.0, 2.0, 1.0]), X).fit().params.to_numpy(),
            statistics_utils.OLS(np.array([2.0, 1.0, 8.0, 4.0]), X).fit().params.to_numpy(),
        ]
    )
    surrogate_stds = surrogate_params.std(axis=0, ddof=1)
    # `permutation_regression_zscore` guards zero-variance surrogate
    # distributions (std == 0) by substituting 1 instead of dividing by
    # zero, so the expected z-scores here must apply the same guard.
    surrogate_stds = np.where(surrogate_stds == 0, 1, surrogate_stds)
    expected_z = (original_params - surrogate_params.mean(axis=0)) / surrogate_stds

    np.testing.assert_allclose(results["z_beta"].to_numpy(), expected_z)


def test_shuffle_data_for_mlm_reassigns_trials_within_subject_and_label(monkeypatch):
    df = pd.DataFrame(
        {
            "participant": ["p1", "p1", "p1", "p1", "p2", "p2", "p2", "p2"],
            "unique_label": ["a", "a", "b", "b", "a", "a", "b", "b"],
            "trial": [1, 2, 1, 2, 1, 2, 1, 2],
            "tfr": [10, 20, 100, 200, 30, 40, 300, 400],
        }
    )
    monkeypatch.setattr(
        statistics_utils.np.random,
        "permutation",
        lambda values: values[::-1],
    )

    shuffled = statistics_utils.shuffle_data_for_mlm(df)

    expected = pd.Series([20, 10, 200, 100, 40, 30, 400, 300], name="tfr")
    pd.testing.assert_series_equal(shuffled["tfr"].reset_index(drop=True), expected)


def test_time_resolved_mlm_preslices_by_timepoint_before_dispatch(monkeypatch):
    """Regression test: `time_resolved_mlm` must pre-slice `smoothed_df` by
    `ts` once in the main process (via `.loc`) and hand each worker only its
    own timepoint's rows, instead of pickling/sending the *full* smoothed_df
    to every parallel worker and filtering inside `process_single_timepoint`."""
    df = pd.DataFrame(
        {
            "ts": [0, 0, 0, 1, 1, 1],
            "participant": ["p1", "p1", "p2", "p1", "p1", "p2"],
            "unique_label": ["a", "a", "a", "a", "a", "a"],
            "trial": [1, 2, 1, 1, 2, 1],
            "tfr": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )

    received = []

    def fake_process_single_timepoint(ts, model_df, formula, lower_group, y, higher_group, trial_key, n_permutations):
        received.append((ts, model_df.copy()))
        return pd.DataFrame({"parameter": ["Intercept"], "raw_beta": [0.0], "ts": [ts]})

    monkeypatch.setattr(statistics_utils, "process_single_timepoint", fake_process_single_timepoint)

    result = statistics_utils.time_resolved_mlm(df, n_jobs=1, n_permutations=1)

    assert len(received) == 2
    for ts, model_df in received:
        # Each worker must receive only the rows for its own ts -- never the
        # full, unsliced smoothed_df.
        assert set(model_df["ts"].unique()) == {ts}
        assert len(model_df) == 3
        assert len(model_df) < len(df)

    assert sorted(result["ts"].tolist()) == [0, 1]
