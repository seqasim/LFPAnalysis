import os
import warnings
from typing import Generator, List, Optional, Tuple, Union

import mne
import numpy as np
import numpy.matlib
import pandas as pd
import scipy as sp
import scipy.special
import statsmodels.api as sm
from joblib import Parallel, delayed
from mne.filter import next_fast_len
from mne.time_frequency import EpochsTFR, EpochsTFRArray
from scipy.signal import hilbert
from scipy.stats.distributions import chi2

from .validation import ensure_dependency


def _mne_connectivity():
    return ensure_dependency(
        "mne_connectivity",
        install_hint="pip install -e '.[analysis]'",
    )


def _clear_output(*args, **kwargs):
    try:
        from IPython.display import clear_output
    except ImportError:
        return None
    return clear_output(*args, **kwargs)


def _ensure_connectivity_imports():
    """Lazy-bind mne_connectivity entry points used by connectivity helpers."""
    global phase_slope_index, spectral_connectivity_epochs, spectral_connectivity_time
    if phase_slope_index is not None:
        return
    mc = _mne_connectivity()
    phase_slope_index = mc.phase_slope_index
    spectral_connectivity_epochs = mc.spectral_connectivity_epochs
    spectral_connectivity_time = mc.spectral_connectivity_time


phase_slope_index = None
spectral_connectivity_epochs = None
spectral_connectivity_time = None


def _crop_buffer_seconds(
    power_or_epochs: Optional[Union["mne.Epochs", np.ndarray]],
    buf_ms: Union[int, float, Tuple[float, float], List[float]],
    sfreq: Optional[float] = None,
) -> Union["mne.Epochs", np.ndarray, Tuple[float, float]]:
    """Trim a start/end time buffer from ``power_or_epochs``.

    ``buf_ms`` may be a scalar (symmetric buffer applied to both edges) or a
    2-element ``(start, end)`` tuple/list for an asymmetric buffer. Values
    are always converted from milliseconds to seconds using true (float)
    division -- ``float(buf_ms) / 1000.0`` -- NOT ``int()`` truncation, so
    sub-second buffers (e.g. 500 ms) are not silently rounded away to zero.

    - If ``power_or_epochs`` exposes a ``.crop()`` method (an MNE
      ``Epochs``/``Evoked``/TFR-like object), a *copy* is cropped and
      returned so the caller's object is never mutated in place.
    - If ``power_or_epochs`` is a raw ``np.ndarray`` (e.g. a connectivity or
      power array shaped ``(n_events, n_times)``), ``sfreq`` must be given
      and a cropped *copy* of the array is returned.
    - If ``power_or_epochs`` is ``None``, the ``(start_s, end_s)`` buffer in
      seconds is returned directly, for callers that only need the buffer
      duration (e.g. to pad a ``time_window`` before cropping themselves).
    """
    if isinstance(buf_ms, (tuple, list)):
        start_s = float(buf_ms[0]) / 1000.0
        end_s = float(buf_ms[1]) / 1000.0
    else:
        start_s = end_s = float(buf_ms) / 1000.0

    if power_or_epochs is None:
        return start_s, end_s

    if hasattr(power_or_epochs, "crop"):
        cropped = power_or_epochs.copy()
        cropped.crop(tmin=cropped.tmin + start_s, tmax=cropped.tmax - end_s)
        return cropped

    if sfreq is None:
        raise ValueError("sfreq is required to crop a raw array buffer.")
    data = power_or_epochs.copy()
    buf_rs = int(round(start_s * sfreq))
    buf_re = int(round(end_s * sfreq))
    return data[:, buf_rs:-buf_re]


def _zscore_against_surrogates(value: np.ndarray, surr_struct: np.ndarray) -> np.ndarray:
    """Z-score ``value`` against surrogate distribution along the last axis."""
    surr_mean = np.nanmean(surr_struct, axis=-1)
    surr_std = np.nanstd(surr_struct, axis=-1)
    surr_std[surr_std == 0] = 1  # avoid div-by-zero NaNs/infs
    return (value - surr_mean) / surr_std


# Helper functions

def find_nearest_value(array: np.ndarray, value: float) -> Tuple[float, int]:
    """Find nearest value and index in array.

    Parameters
    ----------
    array : np.ndarray
        Array of values.
    value : float
        Value of interest.

    Returns
    -------
    tuple
        Tuple containing (nearest_value, index).
    """
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return array[idx], idx



def make_surrogate_data(
    data: Union[mne.Epochs, EpochsTFR],
    method: str = 'swap_epochs',
    n_shuffles: int = 1000,
    rng_seed: int = 42,
    return_generator: bool = True
) -> Union[List[Union[mne.Epochs, EpochsTFR]], Generator[Union[mne.Epochs, EpochsTFR], None, None]]:
    """Create surrogate data for connectivity null hypothesis.

    Parameters
    ----------
    data : mne.Epochs or mne.time_frequency.EpochsTFR
        MNE Epochs object (3D: n_epochs, n_channels, n_times) or
        EpochsTFR object (4D: n_epochs, n_channels, n_freqs, n_times).
    method : str, optional
        Shuffling method. Default is 'swap_epochs'.
    n_shuffles : int, optional
        Number of shuffles. Default is 1000.
    rng_seed : int, optional
        Random seed. Default is 42.
    return_generator : bool, optional
        Whether to return a generator (default True) to avoid materializing all
        surrogates in RAM at once. Set False only when you need a full list.

    Returns
    -------
    list or generator
        Surrogate data (same type as input).
    """
    if method == 'swap_time_blocks':
        surrogate = _shuffle_within_epochs(data, n_shuffles, rng_seed)
    elif method == 'swap_epochs':
        surrogate = _shuffle_epochs(data, n_shuffles, rng_seed)
    else:
        raise ValueError(f"Unknown method: {method}")

    if not return_generator:
        surrogate = [shuffle for shuffle in surrogate]
    return surrogate


def _swap_time_blocks_batch(data: np.ndarray, cutpoints: np.ndarray) -> np.ndarray:
    """Vectorized block swap along the last axis for one cutpoint per series."""

    if data.ndim < 2:
        raise ValueError("data must have at least one leading dimension and one time dimension")
    if cutpoints.ndim != data.ndim - 1:
        raise ValueError("cutpoints must match the leading dimensions of data")

    time_indices = (np.arange(data.shape[-1]) + cutpoints[..., None]) % data.shape[-1]
    return np.take_along_axis(data, time_indices, axis=-1)


def _shuffle_epochs(
    data: Union[mne.Epochs, EpochsTFR],
    n_shuffles: int,
    rng_seed: int
) -> Generator[Union[mne.Epochs, EpochsTFR], None, None]:
    """Shuffle epochs in data.

    For TFR data, the same epoch permutation is applied across all frequencies.

    Parameters
    ----------
    data : mne.Epochs or mne.time_frequency.EpochsTFR
        MNE Epochs object (3D) or EpochsTFR object (4D).
    n_shuffles : int
        Number of shuffles.
    rng_seed : int
        Random seed.

    Yields
    ------
    mne.Epochs or mne.time_frequency.EpochsTFR
        Shuffled data (same type as input).
    """
    is_tfr = isinstance(data, EpochsTFR)
    # TFR.get_data() doesn't have copy argument, Epochs.get_data() does
    if is_tfr:
        data_arr = data.get_data().copy()
    else:
        data_arr = data.get_data(copy=True)
    n_epochs = data_arr.shape[0]
    n_channels = data_arr.shape[1]

    # Create info that matches data dimensions (handle potential mismatch)
    if is_tfr and len(data.info['ch_names']) != n_channels:
        info = mne.pick_info(data.info, sel=range(n_channels), copy=True)
    else:
        info = data.info

    rng = np.random.default_rng(rng_seed)

    for _ in range(n_shuffles):
        perm_idx = rng.random((n_channels, n_epochs)).argsort(axis=1)

        if is_tfr:
            channel_major = np.moveaxis(data_arr, 1, 0)
            surr_arr = np.moveaxis(
                np.take_along_axis(channel_major, perm_idx[:, :, None, None], axis=1),
                0,
                1,
            )
        else:
            channel_major = np.moveaxis(data_arr, 1, 0)
            surr_arr = np.moveaxis(
                np.take_along_axis(channel_major, perm_idx[:, :, None], axis=1),
                0,
                1,
            )

        if is_tfr:
            # Use explicit keyword arguments for EpochsTFRArray
            new_tfr = EpochsTFRArray(
                data=surr_arr,
                info=info,
                times=data.times,
                freqs=data.freqs,
            )
            yield new_tfr
        else:
            new_epochs = mne.EpochsArray(
                surr_arr, info=info, verbose=False,
                events=data.events,
                event_id=data.event_id
            )
            new_epochs.set_annotations(data.annotations)
            yield new_epochs


def _shuffle_within_epochs(
    data: Union[mne.Epochs, EpochsTFR],
    n_shuffles: int,
    rng_seed: int
) -> Generator[Union[mne.Epochs, EpochsTFR], None, None]:
    """Shuffle within epochs by swapping time blocks.

    For TFR data, the same time-block swap is applied across all frequencies.

    Parameters
    ----------
    data : mne.Epochs or mne.time_frequency.EpochsTFR
        MNE Epochs object (3D) or EpochsTFR object (4D).
    n_shuffles : int
        Number of shuffles.
    rng_seed : int
        Random seed.

    Yields
    ------
    mne.Epochs or mne.time_frequency.EpochsTFR
        Shuffled data (same type as input).
    """
    is_tfr = isinstance(data, EpochsTFR)
    # TFR.get_data() doesn't have copy argument, Epochs.get_data() does
    if is_tfr:
        data_arr = data.get_data().copy()
    else:
        data_arr = data.get_data(copy=True)
    n_epochs = data_arr.shape[0]
    n_channels = data_arr.shape[1]
    n_times = data_arr.shape[-1]  # Time is always last dimension

    # Create info that matches data dimensions (handle potential mismatch)
    if is_tfr and len(data.info['ch_names']) != n_channels:
        info = mne.pick_info(data.info, sel=range(n_channels), copy=True)
    else:
        info = data.info

    rng = np.random.default_rng(rng_seed)

    for _ in range(n_shuffles):
        # One cutpoint per epoch/channel (same across frequencies)
        cutpoints = rng.integers(1, n_times, (n_epochs, n_channels))
        if is_tfr:
            surr_arr = _swap_time_blocks_batch(data_arr, cutpoints[:, :, None])
        else:
            surr_arr = _swap_time_blocks_batch(data_arr, cutpoints)

        if is_tfr:
            # Use explicit keyword arguments for EpochsTFRArray
            new_tfr = EpochsTFRArray(
                data=surr_arr,
                info=info,
                times=data.times,
                freqs=data.freqs,
            )
            yield new_tfr
        else:
            new_epochs = mne.EpochsArray(
                surr_arr, info=info, verbose=False,
                events=data.events,
                event_id=data.event_id
            )
            new_epochs.set_annotations(data.annotations)
            yield new_epochs



def make_surrogate_arrays(
    data: np.ndarray,
    method: str = 'swap_epochs',
    n_shuffles: int = 1000,
    rng_seed: int = 42,
    return_generator: bool = True
) -> Union[Generator[np.ndarray, None, None], List[np.ndarray]]:
    """Create lightweight surrogate data from 2D numpy arrays.

    This is a fast alternative to make_surrogate_data for when you only need
    surrogate arrays (e.g., for a single frequency slice from TFR data).

    Parameters
    ----------
    data : np.ndarray
        2D array with shape (n_trials, n_times) or (n_channels, n_times).
        For connectivity analysis, typically pass two arrays separately.
    method : str, optional
        Shuffling method: 'swap_epochs' or 'swap_time_blocks'. Default is 'swap_epochs'.
    n_shuffles : int, optional
        Number of shuffles. Default is 1000.
    rng_seed : int, optional
        Random seed. Default is 42.
    return_generator : bool, optional
        Whether to return generator (memory efficient) or list. Default is True.

    Returns
    -------
    generator or list of np.ndarray
        Surrogate arrays with same shape as input.

    Examples
    --------
    >>> # For TFR connectivity at a specific frequency:
    >>> x = tfr_data._data[:, ch1_idx, freq_idx, :]  # (n_trials, n_times)
    >>> y = tfr_data._data[:, ch2_idx, freq_idx, :]
    >>>
    >>> surr_te = []
    >>> for x_surr in make_surrogate_arrays(x, method='swap_time_blocks', n_shuffles=100):
    ...     surr_te.append(gcte_cc(x_surr, y))
    """
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array, got {data.ndim}D")

    rng = np.random.default_rng(rng_seed)

    def _generate():
        n_trials, n_times = data.shape

        for _ in range(n_shuffles):
            if method == 'swap_epochs':
                # Shuffle trial order
                perm_idx = rng.permutation(n_trials)
                yield data[perm_idx, :]

            elif method == 'swap_time_blocks':
                # Swap time blocks at random cutpoint for each trial
                cutpoints = rng.integers(1, n_times, n_trials)
                yield _swap_time_blocks_batch(data, cutpoints)
            else:
                raise ValueError(f"Unknown method: {method}")

    gen = _generate()
    if return_generator:
        return gen
    else:
        return list(gen)


def _compute_surrogate_te_single(
    surr_idx: int,
    x_data: np.ndarray,
    y_flat: np.ndarray,
    te_k: int,
    surr_method: str,
    rng_seed: int
) -> float:
    """Compute TE for a single surrogate.

    Module-level function for joblib parallelization over surrogates.
    """
    # Generate single surrogate
    rng = np.random.default_rng(rng_seed + surr_idx)
    n_trials, n_times = x_data.shape

    if surr_method == 'swap_epochs':
        perm_idx = rng.permutation(n_trials)
        x_surr = x_data[perm_idx, :]
    elif surr_method == 'swap_time_blocks':
        cutpoints = rng.integers(1, n_times, n_trials)
        x_surr = _swap_time_blocks_batch(x_data, cutpoints)
    else:
        raise ValueError(f"Unknown method: {surr_method}")

    x_surr_flat = x_surr.flatten()
    return gcte_cc(x_surr_flat, y_flat, k=te_k)


def _compute_te_for_pair(
    src_idx: int,
    tgt_idx: int,
    data: np.ndarray,
    freq_indices: np.ndarray,
    t_start: int,
    t_end: int,
    te_k: int,
    n_surr: int,
    surr_method: str,
    pair_idx: int,
    parallelize: bool = False,
    n_jobs: int = -1
) -> np.ndarray:
    """Compute TE for a single source-target pair across frequencies.

    Parallelizes over surrogates when parallelize=True.
    """
    n_freqs_compute = len(freq_indices)
    te_values = np.zeros(n_freqs_compute)
    te_surr = np.zeros((n_freqs_compute, n_surr)) if n_surr > 0 else None

    for fi, freq_idx in enumerate(freq_indices):
        # Extract 2D arrays for this frequency, cropped by buffer
        x = data[:, src_idx, freq_idx, t_start:t_end]
        y = data[:, tgt_idx, freq_idx, t_start:t_end]

        # Flatten for TE computation (concatenate across trials)
        x_flat = x.flatten()
        y_flat = y.flatten()

        # Compute actual TE
        te_values[fi] = gcte_cc(x_flat, y_flat, k=te_k)

        # Compute surrogate TEs
        if n_surr > 0:
            rng_seed = 42 + pair_idx * 1000 + fi  # Unique seed per pair/freq combo

            if parallelize:
                # Parallelize over surrogates
                surr_results = Parallel(n_jobs=n_jobs)(
                    delayed(_compute_surrogate_te_single)(
                        si, x, y_flat, te_k, surr_method, rng_seed
                    ) for si in range(n_surr)
                )
                te_surr[fi, :] = np.array(surr_results)
            else:
                # Serial computation
                for si, x_surr in enumerate(make_surrogate_arrays(
                    x, method=surr_method, n_shuffles=n_surr, rng_seed=rng_seed
                )):
                    x_surr_flat = x_surr.flatten()
                    te_surr[fi, si] = gcte_cc(x_surr_flat, y_flat, k=te_k)

    # Z-score
    if n_surr > 0:
        te_mean = np.nanmean(te_surr, axis=1)
        te_std = np.nanstd(te_surr, axis=1)
        te_std[te_std == 0] = np.nan
        return (te_values - te_mean) / te_std
    else:
        return te_values


def compute_te(
    tfr_data: Union[EpochsTFR, np.ndarray],
    indices: Tuple[np.ndarray, np.ndarray],
    band: Optional[Tuple[float, float]] = None,
    buf_ms: Union[int, Tuple[int, int]] = 1000,
    te_k: int = 1,
    surr_method: str = 'swap_time_blocks',
    n_surr: int = 100,
    parallelize: bool = False,
    n_jobs: int = 8,
    return_freqs: bool = False,
    net: bool = False,
    sfreq: Optional[float] = None,
    freqs: Optional[np.ndarray] = None
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Compute z-scored transfer entropy from TFR data.

    Computes Gaussian-copula transfer entropy (TE) from source to target channels
    at each frequency, z-scored against surrogate distribution.

    Parameters
    ----------
    tfr_data : mne.time_frequency.EpochsTFR or np.ndarray
        Time-frequency representation data with shape (n_epochs, n_channels, n_freqs, n_times).
        Can be either an MNE EpochsTFR object or a 4D numpy array.
    indices : tuple of np.ndarray
        Connectivity indices as (source_indices, target_indices). Each pair
        (source_indices[i], target_indices[i]) defines a connection to compute.
    band : tuple of float, optional
        Frequency band as (low, high) Hz. If provided, only frequencies within
        this band are computed and results are averaged across frequencies.
        If None, all frequencies are computed separately.
    buf_ms : int or tuple of int, optional
        Buffer in milliseconds to exclude from edges. Can be symmetric (int) or
        asymmetric (tuple of start_buf, end_buf). Default is 1000.
    te_k : int, optional
        Number of time lags (history length) for TE computation. Default is 1.
    surr_method : str, optional
        Surrogate method: 'swap_time_blocks' or 'swap_epochs'. Default is 'swap_time_blocks'.
    n_surr : int, optional
        Number of surrogates for z-scoring. Default is 100. Set to 0 for raw TE.
    parallelize : bool, optional
        Whether to parallelize surrogate computation with joblib. Default is False
        (safer for memory-constrained local machines). Enable with ``n_jobs`` when
        you have spare cores and enough RAM for concurrent surrogate workers.
    n_jobs : int, optional
        Number of parallel jobs when ``parallelize=True``. -1 uses all cores.
        Default is -1.
    return_freqs : bool, optional
        Whether to return frequency array along with TE values. Default is False.
    net : bool, optional
        Whether to compute net (directional) transfer entropy as
        TE(source→target) - TE(target→source). Default is False.
    sfreq : float, optional
        Sampling frequency in Hz. Required if tfr_data is a numpy array.
    freqs : np.ndarray, optional
        Array of frequencies in Hz corresponding to the frequency dimension.
        Required if tfr_data is a numpy array.

    Returns
    -------
    te_zscored : np.ndarray
        Z-scored transfer entropy. Shape depends on inputs:
        - If band is None: (n_pairs, n_freqs)
        - If band is provided: (n_pairs,) averaged across frequencies in band
        If net=True, returns the difference TE(A→B) - TE(B→A).
    freqs : np.ndarray, optional
        Frequency array (only if return_freqs=True and band is None).

    Examples
    --------
    >>> # Compute TE for all frequencies (EpochsTFR input)
    >>> te_z = compute_te(tfr_data, indices=(np.array([0]), np.array([1])))
    >>>
    >>> # Compute TE averaged within theta band
    >>> te_z = compute_te(tfr_data, indices=(np.array([0]), np.array([1])), band=(4, 8))
    >>>
    >>> # Multiple pairs with parallelization
    >>> sources = np.array([0, 0, 1])
    >>> targets = np.array([1, 2, 2])
    >>> te_z = compute_te(tfr_data, indices=(sources, targets), n_surr=500, parallelize=True)
    >>>
    >>> # Compute net TE (directional information flow)
    >>> te_net = compute_te(tfr_data, indices=(sources, targets), net=True)
    >>>
    >>> # Using a 4D numpy array instead of EpochsTFR
    >>> data_array = tfr_data.get_data()  # shape: (n_epochs, n_channels, n_freqs, n_times)
    >>> te_z = compute_te(data_array, indices=(sources, targets),
    ...                   sfreq=500, freqs=np.arange(4, 50))
    """
    # Handle input type: EpochsTFR or numpy array
    if isinstance(tfr_data, np.ndarray):
        if tfr_data.ndim != 4:
            raise ValueError(f"Expected 4D array (n_epochs, n_channels, n_freqs, n_times), "
                           f"got {tfr_data.ndim}D array")
        if sfreq is None:
            raise ValueError("sfreq must be provided when tfr_data is a numpy array")
        if freqs is None:
            raise ValueError("freqs must be provided when tfr_data is a numpy array")
        data = tfr_data
        freqs = np.asarray(freqs)
    else:
        # Assume EpochsTFR
        data = tfr_data.get_data()  # (n_epochs, n_channels, n_freqs, n_times)
        sfreq = tfr_data.info['sfreq']
        freqs = tfr_data.freqs

    n_epochs, n_channels, n_freqs, n_times = data.shape

    # Parse indices
    source_indices = np.atleast_1d(indices[0])
    target_indices = np.atleast_1d(indices[1])
    n_pairs = len(source_indices)

    if len(target_indices) != n_pairs:
        raise ValueError("source_indices and target_indices must have same length")

    # Determine frequency mask
    if band is not None:
        freq_mask = (freqs >= band[0]) & (freqs <= band[1])
        freq_indices = np.where(freq_mask)[0]
    else:
        freq_indices = np.arange(n_freqs)

    n_freqs_compute = len(freq_indices)

    # Compute buffer in samples
    if isinstance(buf_ms, (int, float)):
        buf_start = int((buf_ms / 1000) * sfreq)
        buf_end = int((buf_ms / 1000) * sfreq)
    else:
        buf_start = int((buf_ms[0] / 1000) * sfreq)
        buf_end = int((buf_ms[1] / 1000) * sfreq)

    # Time indices after buffer cropping
    t_start = buf_start
    t_end = n_times - buf_end if buf_end > 0 else n_times

    # Validate buffer doesn't exceed data
    n_times_cropped = t_end - t_start
    if n_times_cropped <= te_k:
        raise ValueError(
            f"Buffer too large: {buf_ms}ms leaves only {n_times_cropped} time points, "
            f"but need > {te_k} for te_k={te_k}. "
            f"Total time points: {n_times}, sfreq: {sfreq}Hz. "
            f"Try reducing buf_ms or using a shorter te_k."
        )

    # Compute for all pairs (forward direction: source → target)
    # Parallelization happens over surrogates within _compute_te_for_pair
    te_forward = np.zeros((n_pairs, n_freqs_compute))
    for pi in range(n_pairs):
        te_forward[pi, :] = _compute_te_for_pair(
            source_indices[pi], target_indices[pi], data, freq_indices,
            t_start, t_end, te_k, n_surr, surr_method, pi,
            parallelize=parallelize, n_jobs=n_jobs
        )

    # Compute reverse direction if net=True (target → source)
    if net:
        te_reverse = np.zeros((n_pairs, n_freqs_compute))
        for pi in range(n_pairs):
            te_reverse[pi, :] = _compute_te_for_pair(
                target_indices[pi], source_indices[pi], data, freq_indices,
                t_start, t_end, te_k, n_surr, surr_method, pi + n_pairs,
                parallelize=parallelize, n_jobs=n_jobs
            )
        # Net TE: forward - reverse
        te_all = te_forward - te_reverse
    else:
        te_all = te_forward

    # Average across frequencies if band is specified
    if band is not None:
        te_result = np.nanmean(te_all, axis=1)  # (n_pairs,)
        if return_freqs:
            return te_result, freqs[freq_indices]
        return te_result
    else:
        if return_freqs:
            return te_all, freqs[freq_indices]
        return te_all


def make_seed_target_df(elec_df: pd.DataFrame, epochs: mne.Epochs, source_roi: str, target_roi: str) -> pd.DataFrame:
    """Create seed-target DataFrame for connectivity.

    Required electrode columns: ``label``, ``hemisphere``, ``salman_region``
    (lab-specific ROI labels from anatomy tables / ``select_rois_picks``).

    Parameters
    ----------
    elec_df : pd.DataFrame
        Electrode DataFrame.
    epochs : mne.Epochs
        MNE Epochs object.
    source_roi : str
        Source ROI name (matched against ``salman_region``).
    target_roi : str
        Target ROI name (matched against ``salman_region``).

    Returns
    -------
    pd.DataFrame
        Seed-target DataFrame.
    """

    seed_target_df = pd.DataFrame(columns=['seed', 'target'], index=['l', 'r'])

    for hemi in ['l', 'r']:
        # `.values` on a pandas >=2 "string" dtype column returns a
        # `StringArray`, which `mne.pick_channels` rejects outright (it only
        # accepts list/tuple/ndarray). Coerce to a plain object ndarray so
        # this works regardless of the inferred dtype of `label`.
        source_ix = np.asarray(
            elec_df[(elec_df.hemisphere.str.lower()==hemi) & (elec_df.salman_region==source_roi)].label.tolist(),
            dtype=object,
        )
        target_ix = np.asarray(
            elec_df[(elec_df.hemisphere.str.lower()==hemi) & (elec_df.salman_region==target_roi)].label.tolist(),
            dtype=object,
        )

        seed_target_df.loc[hemi, 'seed'] = []
        seed_target_df.loc[hemi, 'target'] = []

        if (len(source_ix) > 0) & (len(target_ix) > 0):
            # mne.pick_channels may return a list or an ndarray depending on
            # version; normalize to a list before extending.
            source_channels = list(mne.pick_channels(epochs.ch_names, source_ix))
            target_channels = list(mne.pick_channels(epochs.ch_names, target_ix))
            seed_target_df.loc[hemi, 'seed'].extend(source_channels)
            seed_target_df.loc[hemi, 'target'].extend(target_channels)

    seed_target_df = seed_target_df[
                (seed_target_df['seed'].map(lambda d: len(d) > 0)) & (seed_target_df['target'].map(lambda d: len(d) > 0))]


    return seed_target_df


### 2/18/25: Add in gaussian-copula mutual information connectivity measures from Ince et al. 2017
### Source: https://github.com/robince/gcmi/blob/master/python/gcmi.py
"""
Gaussian copula mutual information estimation
"""

def ctransform(x: np.ndarray) -> np.ndarray:
    """Copula transformation (empirical CDF).

    Parameters
    ----------
    x : np.ndarray
        Input data.

    Returns
    -------
    np.ndarray
        Empirical CDF values.
    """

    xi = np.argsort(np.atleast_2d(x))
    xr = np.argsort(xi)
    cx = (xr+1).astype(float) / (xr.shape[-1]+1)
    return cx


def copnorm(x: np.ndarray) -> np.ndarray:
    """Copula normalization.

    Parameters
    ----------
    x : np.ndarray
        Input data.

    Returns
    -------
    np.ndarray
        Standard normal samples.
    """
    #cx = sp.stats.norm.ppf(ctransform(x))
    cx = sp.special.ndtri(ctransform(x))
    return cx


def mi_gg(x: np.ndarray, y: np.ndarray, biascorrect: bool = True, demeaned: bool = False) -> float:
    """Compute mutual information between Gaussian variables.

    Parameters
    ----------
    x : np.ndarray
        First variable.
    y : np.ndarray
        Second variable.
    biascorrect : bool, optional
        Whether to apply bias correction. Default is True.
    demeaned : bool, optional
        Whether data is already demeaned. Default is False.

    Returns
    -------
    float
        Mutual information in bits.
    """

    x = np.atleast_2d(x)
    y = np.atleast_2d(y)
    if x.ndim > 2 or y.ndim > 2:
        raise ValueError("x and y must be at most 2d")
    Ntrl = x.shape[1]
    Nvarx = x.shape[0]
    Nvary = y.shape[0]
    Nvarxy = Nvarx+Nvary

    if y.shape[1] != Ntrl:
        raise ValueError("number of trials do not match")

    # joint variable
    xy = np.vstack((x,y))
    if not demeaned:
        xy = xy - xy.mean(axis=1)[:,np.newaxis]
    Cxy = np.dot(xy,xy.T) / float(Ntrl - 1)
    # submatrices of joint covariance
    Cx = Cxy[:Nvarx,:Nvarx]
    Cy = Cxy[Nvarx:,Nvarx:]

    chCxy = np.linalg.cholesky(Cxy)
    chCx = np.linalg.cholesky(Cx)
    chCy = np.linalg.cholesky(Cy)

    # entropies in nats
    # normalizations cancel for mutual information
    HX = np.sum(np.log(np.diagonal(chCx))) # + 0.5*Nvarx*(np.log(2*np.pi)+1.0)
    HY = np.sum(np.log(np.diagonal(chCy))) # + 0.5*Nvary*(np.log(2*np.pi)+1.0)
    HXY = np.sum(np.log(np.diagonal(chCxy))) # + 0.5*Nvarxy*(np.log(2*np.pi)+1.0)

    ln2 = np.log(2)
    if biascorrect:
        psiterms = sp.special.psi((Ntrl - np.arange(1,Nvarxy+1)).astype(float)/2.0) / 2.0
        dterm = (ln2 - np.log(Ntrl-1.0)) / 2.0
        HX = HX - Nvarx*dterm - psiterms[:Nvarx].sum()
        HY = HY - Nvary*dterm - psiterms[:Nvary].sum()
        HXY = HXY - Nvarxy*dterm - psiterms[:Nvarxy].sum()

    # MI in bits
    mi = (HX + HY - HXY) / ln2
    return mi


def gcmi_cc(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Gaussian-copula mutual information.

    Parameters
    ----------
    x : np.ndarray
        First variable.
    y : np.ndarray
        Second variable.

    Returns
    -------
    float
        Mutual information in bits.
    """

    x = np.atleast_2d(x)
    y = np.atleast_2d(y)
    if x.ndim > 2 or y.ndim > 2:
        raise ValueError("x and y must be at most 2d")
    Ntrl = x.shape[1]
    Nvarx = x.shape[0]
    Nvary = y.shape[0]

    if y.shape[1] != Ntrl:
        raise ValueError("number of trials do not match")

    # check for repeated values
    for xi in range(Nvarx):
        if (np.unique(x[xi,:]).size / float(Ntrl)) < 0.9:
            warnings.warn("Input x has more than 10% repeated values")
            break
    for yi in range(Nvary):
        if (np.unique(y[yi,:]).size / float(Ntrl)) < 0.9:
            warnings.warn("Input y has more than 10% repeated values")
            break

    # copula normalization
    cx = copnorm(x)
    cy = copnorm(y)
    # parametric Gaussian MI
    mi = mi_gg(cx,cy,True,True)
    return mi


def gcte_cc(x: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    """Compute Gaussian-copula transfer entropy from X to Y.

    Transfer entropy TE(X→Y) measures directed information flow from X to Y.
    Uses copula normalization for robustness to non-Gaussian marginals.

    Parameters
    ----------
    x : np.ndarray
        Source time series (1D array).
    y : np.ndarray
        Target time series (1D array).
    k : int, optional
        Number of time lags (history length). Default is 1.

    Returns
    -------
    float
        Transfer entropy in bits.
    """
    x = np.atleast_1d(x).flatten()
    y = np.atleast_1d(y).flatten()

    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    n = len(x)
    if n <= k:
        raise ValueError("Time series length must be greater than lag k")

    # Check for repeated values (copula normalization needs unique ranks)
    if (np.unique(x).size / float(n)) < 0.9:
        warnings.warn("Input x has more than 10% repeated values")
    if (np.unique(y).size / float(n)) < 0.9:
        warnings.warn("Input y has more than 10% repeated values")

    # Copula normalization of full time series
    cx = copnorm(x.reshape(1, -1)).flatten()
    cy = copnorm(y.reshape(1, -1)).flatten()

    Ntrl = n - k

    # Create lagged embeddings from copula-normalized data
    y_future = cy[k:].reshape(1, -1)
    y_past = np.vstack([cy[k-i-1:n-i-1] for i in range(k)])
    x_past = np.vstack([cx[k-i-1:n-i-1] for i in range(k)])

    # Demean (should already be ~zero mean after copnorm, but ensure it)
    y_future = y_future - y_future.mean(axis=1, keepdims=True)
    y_past = y_past - y_past.mean(axis=1, keepdims=True)
    x_past = x_past - x_past.mean(axis=1, keepdims=True)

    # Stack for joint distributions
    y_f_y_p = np.vstack([y_future, y_past])
    y_p_x_p = np.vstack([y_past, x_past])
    y_f_y_p_x_p = np.vstack([y_future, y_past, x_past])

    # Covariance matrices
    C_y_p = np.dot(y_past, y_past.T) / float(Ntrl - 1)
    C_y_f_y_p = np.dot(y_f_y_p, y_f_y_p.T) / float(Ntrl - 1)
    C_y_p_x_p = np.dot(y_p_x_p, y_p_x_p.T) / float(Ntrl - 1)
    C_y_f_y_p_x_p = np.dot(y_f_y_p_x_p, y_f_y_p_x_p.T) / float(Ntrl - 1)

    eps = 1e-10
    C_y_p = C_y_p + eps * np.eye(C_y_p.shape[0])
    C_y_f_y_p = C_y_f_y_p + eps * np.eye(C_y_f_y_p.shape[0])
    C_y_p_x_p = C_y_p_x_p + eps * np.eye(C_y_p_x_p.shape[0])
    C_y_f_y_p_x_p = C_y_f_y_p_x_p + eps * np.eye(C_y_f_y_p_x_p.shape[0])

    # Entropies via Cholesky
    chC_y_p = np.linalg.cholesky(C_y_p)
    chC_y_f_y_p = np.linalg.cholesky(C_y_f_y_p)
    chC_y_p_x_p = np.linalg.cholesky(C_y_p_x_p)
    chC_y_f_y_p_x_p = np.linalg.cholesky(C_y_f_y_p_x_p)

    H_y_p = np.sum(np.log(np.diagonal(chC_y_p)))
    H_y_f_y_p = np.sum(np.log(np.diagonal(chC_y_f_y_p)))
    H_y_p_x_p = np.sum(np.log(np.diagonal(chC_y_p_x_p)))
    H_y_f_y_p_x_p = np.sum(np.log(np.diagonal(chC_y_f_y_p_x_p)))

    ln2 = np.log(2)

    # Bias correction
    N_y_p = k
    N_y_f_y_p = k + 1
    N_y_p_x_p = 2 * k
    N_y_f_y_p_x_p = 2 * k + 1

    max_dim = N_y_f_y_p_x_p
    psiterms = sp.special.psi((Ntrl - np.arange(1, max_dim + 1)).astype(float) / 2.0) / 2.0
    dterm = (ln2 - np.log(Ntrl - 1.0)) / 2.0

    H_y_p = H_y_p - N_y_p * dterm - psiterms[:N_y_p].sum()
    H_y_f_y_p = H_y_f_y_p - N_y_f_y_p * dterm - psiterms[:N_y_f_y_p].sum()
    H_y_p_x_p = H_y_p_x_p - N_y_p_x_p * dterm - psiterms[:N_y_p_x_p].sum()
    H_y_f_y_p_x_p = H_y_f_y_p_x_p - N_y_f_y_p_x_p * dterm - psiterms[:N_y_f_y_p_x_p].sum()

    # Conditional entropies and TE
    H_y_f_given_y_p = H_y_f_y_p - H_y_p
    H_y_f_given_y_p_x_p = H_y_f_y_p_x_p - H_y_p_x_p

    TE = (H_y_f_given_y_p - H_y_f_given_y_p_x_p) / ln2

    return TE


def phase_gcmi(mne_data: mne.Epochs, seed_to_target: Tuple[np.ndarray, np.ndarray], freqs0: Tuple[float, float], freqs1: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Compute phase-based Gaussian-copula mutual information.

    Parameters
    ----------
    mne_data : mne.Epochs
        MNE epochs object.
    seed_to_target : tuple
        Seed-to-target indices as (seed_indices, target_indices).
    freqs0 : tuple
        Frequency range for first signal as (low, high).
    freqs1 : tuple, optional
        Frequency range for second signal as (low, high). Default is None.

    Returns
    -------
    np.ndarray
        Pairwise connectivity matrix.
    """

    nevents = mne_data._data.shape[0]
    ntimes = mne_data._data.shape[-1]
    nfft = next_fast_len(ntimes)
    # npairs = len(seed_to_target[0])
    nsource = len(np.unique(seed_to_target[0]))
    ntarget = len(np.unique(seed_to_target[1]))

    if freqs1 is None:
        # Assume within-frequency coupling
        freqs1 = freqs0

    signal0 = np.asarray(mne_data._data[:, np.unique(seed_to_target[0]), :], dtype=np.float64)
    signal1 = np.asarray(mne_data._data[:, np.unique(seed_to_target[1]), :], dtype=np.float64)

    signal0_filt = mne.filter.filter_data(
        signal0,
        mne_data.info["sfreq"],
        l_freq=freqs0[0],
        h_freq=freqs0[1],
    )
    signal1_filt = mne.filter.filter_data(
        signal1,
        mne_data.info["sfreq"],
        l_freq=freqs1[0],
        h_freq=freqs1[1],
    )
    gcmi = []
    for ei in range(nevents):
        signal0_hilbert = hilbert(signal0_filt[ei, :, :], N=nfft, axis=-1)[..., :ntimes]
        # normalize the complex number by the amplitude

        # signal0_phase = np.angle(signal0_hilbert)
        signal1_hilbert = hilbert(signal1_filt[ei, :, :], N=nfft, axis=-1)[..., :ntimes]



        # compute gcmi for each source to all targets
        gcmi_mat = []
        for source_ix in range(nsource):
            for target_ix in range(ntarget):
                signal0_hilbert_elec = np.squeeze(signal0_hilbert[source_ix, :])
                signal1_hilbert_elec = np.squeeze(signal1_hilbert[target_ix, :])

                # convert hilbert to 2d normalize phase representations, guarding
                # against zero-amplitude samples (e.g. all-zero/flat signal) that
                # would otherwise divide by zero and produce NaNs.
                signal0_amp = np.abs(signal0_hilbert_elec)
                signal0_amp[signal0_amp == 0] = 1
                signal0_phase_norm = signal0_hilbert_elec / signal0_amp

                signal0_2dphase = np.vstack([np.real(signal0_phase_norm),
                                     np.imag(signal0_phase_norm)])

                signal1_amp = np.abs(signal1_hilbert_elec)
                signal1_amp[signal1_amp == 0] = 1
                signal1_phase_norm = signal1_hilbert_elec / signal1_amp
                signal1_2dphase = np.vstack([np.real(signal1_phase_norm),
                                     np.imag(signal1_phase_norm)])

                mi = gcmi_cc(signal0_2dphase, signal1_2dphase)
                gcmi_mat.append(mi)

        gcmi.append(gcmi_mat)

    pairwise_connectivity = np.stack(gcmi) # size is (nevents, ntarget, nsource)

    return pairwise_connectivity

def amp_amp_coupling(mne_data: mne.Epochs, seed_to_target: Tuple[np.ndarray, np.ndarray], freqs0: Tuple[float, float], freqs1: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Compute amplitude-amplitude coupling.

    Parameters
    ----------
    mne_data : mne.Epochs
        MNE epochs object.
    seed_to_target : tuple
        Seed-to-target indices as (seed_indices, target_indices).
    freqs0 : tuple
        Frequency range for first signal as (low, high).
    freqs1 : tuple, optional
        Frequency range for second signal as (low, high). Default is None.

    Returns
    -------
    np.ndarray
        Pairwise connectivity matrix.
    """

    nevents = mne_data._data.shape[0]
    ntimes = mne_data._data.shape[-1]
    nfft = next_fast_len(ntimes)
    # npairs = len(seed_to_target[0])
    nsource = len(np.unique(seed_to_target[0]))
    ntarget = len(np.unique(seed_to_target[1]))

    if freqs1 is None:
        # Assume within-frequency coupling
        freqs1 = freqs0

    signal0 = np.asarray(mne_data._data[:, np.unique(seed_to_target[0]), :], dtype=np.float64)
    signal1 = np.asarray(mne_data._data[:, np.unique(seed_to_target[1]), :], dtype=np.float64)

    signal0_filt = mne.filter.filter_data(
        signal0,
        mne_data.info["sfreq"],
        l_freq=freqs0[0],
        h_freq=freqs0[1],
    )
    signal1_filt = mne.filter.filter_data(
        signal1,
        mne_data.info["sfreq"],
        l_freq=freqs1[0],
        h_freq=freqs1[1],
    )

    corrs = []

    for ei in range(nevents):
        signal0_hilbert = hilbert(signal0_filt[ei, :, :], N=nfft, axis=-1)[..., :ntimes]
        signal0_amp = np.abs(signal0_hilbert)
        signal1_hilbert = hilbert(signal1_filt[ei, :, :], N=nfft, axis=-1)[..., :ntimes]
        signal1_amp = np.abs(signal1_hilbert)

        # Square and log the analytical amplitude: https://www.nature.com/articles/nn.3101#Sec15
        signal0_amp *= signal0_amp
        signal1_amp *= signal1_amp
        # Guard against exact-zero (or float32-underflowed) squared amplitude
        # right before the log, since log(0) would otherwise produce -inf
        # and poison downstream sums. Guarding pre-squaring is not enough:
        # squaring a tiny-but-nonzero float32 amplitude can itself underflow
        # to exactly 0.0.
        signal0_amp[signal0_amp == 0] = np.finfo(signal0_amp.dtype).tiny
        signal1_amp[signal1_amp == 0] = np.finfo(signal1_amp.dtype).tiny
        np.log(signal0_amp, out=signal0_amp)
        np.log(signal1_amp, out=signal1_amp)

        # subtract mean
        signal0_amp_nomean = signal0_amp - np.mean(signal0_amp, axis=-1, keepdims=True)
        signal1_amp_nomean = signal1_amp - np.mean(signal1_amp, axis=-1, keepdims=True)

        # compute variances using linalg.norm (square, sum, sqrt) since mean=0
        signal0_amp_std = np.linalg.norm(signal0_amp_nomean, axis=-1)
        signal0_amp_std[signal0_amp_std == 0] = 1
        signal1_amp_std = np.linalg.norm(signal1_amp_nomean, axis=-1)
        signal1_amp_std[signal1_amp_std == 0] = 1

        # compute correlation for each source to all targets
        corr_mat = []
        for source_ix in range(nsource):
            for target_ix in range(ntarget):
                signal0_amp_elec = np.squeeze(signal0_amp_nomean[source_ix, :])
                signal1_amp_elec = np.squeeze(signal1_amp_nomean[target_ix, :])
                corr = np.sum(signal1_amp_elec * signal0_amp_elec)
                corr /= signal0_amp_std[source_ix]
                corr /= signal1_amp_std[target_ix]
                corr_mat.append(corr)

        corrs.append(corr_mat)

    pairwise_connectivity = np.stack(corrs) # size is (nevents, ntarget, nsource)
    # reshape so all pairs are in order:


    return pairwise_connectivity

def compute_gc_tr(mne_data: Optional[mne.Epochs] = None, band: Optional[Tuple[float, float]] = None, indices: Optional[Tuple[np.ndarray, np.ndarray]] = None, freqs: Optional[np.ndarray] = None, n_cycles: Optional[Union[float, np.ndarray]] = None, rank: Optional[int] = None,
gc_n_lags: int = 5, buf_ms: int = 1000, avg_over_dim: str = 'time') -> np.ndarray:
    """Compute Granger causality time-resolved.

    Parameters
    ----------
    mne_data : mne.Epochs, optional
        MNE epochs object.
    band : tuple, optional
        Frequency band as (low, high).
    indices : tuple, optional
        Connectivity indices as (seed_indices, target_indices).
    freqs : np.ndarray, optional
        Frequency array.
    n_cycles : float or np.ndarray, optional
        Number of cycles.
    rank : int, optional
        Rank parameter.
    gc_n_lags : int, optional
        Number of lags. Default is 15.
    buf_ms : int, optional
        Buffer in milliseconds. Default is 1000.
    avg_over_dim : str, optional
        Dimension to average over. Default is 'time'.

    Returns
    -------
    np.ndarray
        Granger causality results.
    """

    _ensure_connectivity_imports()
    indices_ab = (np.array([np.unique(indices[0]).tolist()]), np.array([np.unique(indices[1]).tolist()]))  # A => B
    indices_ba = (np.array([np.unique(indices[1]).tolist()]), np.array([np.unique(indices[0]).tolist()]))  # B => A

    if avg_over_dim == 'epochs':
        # compute Granger causality
        gc_ab = spectral_connectivity_epochs(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc"],
            indices=indices_ab,
            fmin=band[0], fmax=band[1],
            rank=rank,
            gc_n_lags=gc_n_lags,
            verbose='ERROR')
        # A => B
        gc_ba = spectral_connectivity_epochs(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc"],
            indices=indices_ba,
            fmin=band[0], fmax=band[1],
            rank=rank,
            gc_n_lags=gc_n_lags,
            verbose='ERROR')
        # B => A

        # compute GC on time-reversed signals
        gc_tr_ab = spectral_connectivity_epochs(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc_tr"],
            indices=indices_ab,
            fmin=band[0], fmax=band[1],
            rank=rank,
            gc_n_lags=gc_n_lags,
            verbose='ERROR')
        # TR[A => B]

        gc_tr_ba = spectral_connectivity_epochs(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc_tr"],
            indices=indices_ba,
            fmin=band[0], fmax=band[1],
            rank=rank,
            gc_n_lags=gc_n_lags,
            verbose='ERROR')
        # TR[B => A]
    elif avg_over_dim =='time':
        # compute Granger causality
        gc_ab = spectral_connectivity_time(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc"],
            indices=indices_ab,
            fmin=band[0], fmax=band[1],
            freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
            rank=rank,
            padding=(buf_ms / 1000),
            n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
            gc_n_lags=gc_n_lags,
            verbose='ERROR')

        # A => B
        gc_ba = spectral_connectivity_time(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc"],
            indices=indices_ba,
            fmin=band[0], fmax=band[1],
            freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
            rank=rank,
            padding=(buf_ms / 1000),
            n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
            gc_n_lags=gc_n_lags,
            verbose='ERROR')
        # B => A

        # compute GC on time-reversed signals
        gc_tr_ab = spectral_connectivity_time(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc_tr"],
            indices=indices_ab,
            fmin=band[0], fmax=band[1],
            freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
            rank=rank,
            padding=(buf_ms / 1000),
            n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
            gc_n_lags=gc_n_lags,
            verbose='ERROR')
        # TR[A => B]

        gc_tr_ba = spectral_connectivity_time(
            mne_data,
            sfreq = mne_data.info['sfreq'],
            method=["gc_tr"],
            indices=indices_ba,
            fmin=band[0], fmax=band[1],
            freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
            rank=rank,
            padding=(buf_ms / 1000),
            n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
            gc_n_lags=gc_n_lags,
            verbose='ERROR')
        # TR[B => A]

    net_gc = gc_ab.get_data() - gc_ba.get_data()  # [A => B] - [B => A]

    # compute net GC on time-reversed signals (TR[A => B] - TR[B => A])
    net_gc_tr = gc_tr_ab.get_data() - gc_tr_ba.get_data()

    # compute TRGC
    gc_tr = net_gc - net_gc_tr

    if avg_over_dim =='time':
        return gc_tr.mean(axis=-1)
    else:
        return np.squeeze(gc_tr)

def compute_surr_connectivity_epochs(surr_mne: mne.Epochs, indices: Tuple[np.ndarray, np.ndarray], metric: str, band: Tuple[float, float], freqs: np.ndarray, n_cycles: Union[float, np.ndarray], surr_method: str = 'swap_epochs', rng_seed: Optional[int] = None,
gc_n_lags: int = 5, buf_ms: int = 1000) -> np.ndarray:
    """Compute surrogate connectivity over epochs.

    Parameters
    ----------
    surr_mne : mne.Epochs
        Surrogate MNE epochs.
    indices : tuple
        Connectivity indices as (seed_indices, target_indices).
    metric : str
        Connectivity metric.
    band : tuple
        Frequency band as (low, high).
    freqs : np.ndarray
        Frequency array.
    n_cycles : float or np.ndarray
        Number of cycles.
    surr_method : str, optional
        Surrogate method. Default is 'swap_epochs'.
    rng_seed : int, optional
        Random seed.
    gc_n_lags : int, optional
        Number of lags. Default is 15.
    buf_ms : int, optional
        Buffer in milliseconds. Default is 1000.

    Returns
    -------
    np.ndarray
        Surrogate connectivity results.
    """

    _ensure_connectivity_imports()
    n_pairs = len(indices[0])



    if metric == 'psi':
        surr_conn = np.squeeze(phase_slope_index(surr_mne,
                                                    indices=indices,
                                                    sfreq=surr_mne.info['sfreq'],
                                                    mode='cwt_morlet',
                                                    fmin=band[0], fmax=band[1],
                                                    cwt_freqs=freqs,
                                                    cwt_n_cycles=n_cycles,
                                                    verbose='warning').get_data()[:, 0])
    elif metric == 'cacoh':
        surr_conn = np.abs(np.squeeze(spectral_connectivity_epochs(surr_mne,
                                                        indices=indices,
                                                        method=metric,
                                                        sfreq=surr_mne.info['sfreq'],
                                                        mode='cwt_morlet',
                                                        fmin=band[0], fmax=band[1], faverage=True,
                                                        cwt_freqs=freqs,
                                                        cwt_n_cycles=n_cycles,
                                                        verbose='ERROR').get_data()))
    elif metric == 'granger':
        surr_conn = compute_gc_tr(mne_data=surr_mne,
                    band=band,
                    indices=indices,
                    freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
                    n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
                    rank=None,
                    gc_n_lags=gc_n_lags,
                    buf_ms=buf_ms,
                    avg_over_dim='epochs')

    else:
        surr_conn = np.squeeze(spectral_connectivity_epochs(surr_mne,
                                                        indices=indices,
                                                        method=metric,
                                                        sfreq=surr_mne.info['sfreq'],
                                                        mode='cwt_morlet',
                                                        fmin=band[0], fmax=band[1], faverage=True,
                                                        cwt_freqs=freqs,
                                                        cwt_n_cycles=n_cycles,
                                                       verbose='ERROR').get_data()[:, 0])
    if metric != 'granger':
        if n_pairs == 1:
            # reshape data
            surr_conn = surr_conn.reshape((surr_conn.shape[0], n_pairs))

        # crop the buffer now:
        surr_conn = _crop_buffer_seconds(surr_conn, buf_ms, sfreq=surr_mne.info['sfreq'])

    return surr_conn


def compute_surr_connectivity_time(surr_mne: mne.Epochs, indices: Tuple[np.ndarray, np.ndarray], metric: str, band: Tuple[float, float], freqs: np.ndarray, n_cycles: Union[float, np.ndarray], buf_ms: Union[int, Tuple[int, int]], surr_method: str = 'swap_epochs', rng_seed: int = 42,
gc_n_lags: int = 5) -> np.ndarray:
    """Compute surrogate connectivity over time.

    Parameters
    ----------
    surr_mne : mne.Epochs
        Surrogate MNE epochs.
    indices : tuple
        Connectivity indices as (seed_indices, target_indices).
    metric : str
        Connectivity metric.
    band : tuple
        Frequency band as (low, high).
    freqs : np.ndarray
        Frequency array.
    n_cycles : float or np.ndarray
        Number of cycles.
    buf_ms : int or tuple
        Buffer in milliseconds.
    surr_method : str, optional
        Surrogate method. Default is 'swap_epochs'.
    rng_seed : int, optional
        Random seed. Default is 42.
    gc_n_lags : int, optional
        Number of lags. Default is 15.

    Returns
    -------
    np.ndarray
        Surrogate connectivity results.
    """

    _ensure_connectivity_imports()
    n_pairs = len(indices[0])

    if metric == 'granger':
        surr_conn = compute_gc_tr(mne_data=surr_mne,
                    band=band,
                    indices=indices,
                    freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
                    n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
                    rank=None,
                    gc_n_lags=gc_n_lags,
                    buf_ms=buf_ms,
                    avg_over_dim='time')
    else:
        surr_conn = np.squeeze(spectral_connectivity_time(data=surr_mne,
                                    freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
                                    average=False,
                                    indices=indices,
                                    method=metric,
                                    sfreq=surr_mne.info['sfreq'],
                                    mode='cwt_morlet',
                                    fmin=band[0], fmax=band[1], faverage=True,
                                    padding=(buf_ms / 1000),
                                    n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
                                    rank=None,
                                    gc_n_lags=gc_n_lags,
                                    verbose='ERROR').get_data())

    if n_pairs == 1:
        # reshape data
        surr_conn = surr_conn.reshape((surr_conn.shape[0], n_pairs))

    return surr_conn


def compute_connectivity(mne_data: Optional[mne.Epochs] = None, band: Optional[Tuple[float, float]] = None, metric: Optional[str] = None, indices: Optional[Tuple[np.ndarray, np.ndarray]] = None, freqs: Optional[np.ndarray] = None, n_cycles: Optional[Union[float, np.ndarray]] = None, buf_ms: int = 1000, avg_over_dim: str = 'time', surr_method: str = 'swap_epochs', n_surr: int = 500, parallelize: bool = False, band1: Optional[Tuple[float, float]] = None, gc_n_lags: int = 7, time_window: Optional[Tuple[float, float]] = None, n_jobs: int = 1) -> np.ndarray:
    """Compute connectivity metrics (advanced utility).

    Return shapes vary by ``metric`` and ``avg_over_dim`` (``'time'`` vs
    ``'epochs'``). Surrogate count defaults (``n_surr=500``) are heavy for
    beginners — start smaller. Prefer ``make_surrogate_arrays`` when you only
    need array surrogates. Requires ``mne-connectivity``
    (``pip install -e '.[analysis]'``).

    Parameters
    ----------
    mne_data : mne.Epochs, optional
        MNE epochs object.
    band : tuple, optional
        Frequency band as (low, high).
    metric : str, optional
        Connectivity metric.
    indices : tuple, optional
        Connectivity indices as (seed_indices, target_indices).
    freqs : np.ndarray, optional
        Frequency array.
    n_cycles : float or np.ndarray, optional
        Number of cycles.
    buf_ms : int, optional
        Buffer in milliseconds. Default is 1000.
    avg_over_dim : str, optional
        Dimension to average over. Default is 'time'.
    surr_method : str, optional
        Surrogate method. Default is 'swap_epochs'.
    n_surr : int, optional
        Number of surrogates. Default is 500.
    parallelize : bool, optional
        Whether to parallelize. Default is False.
    band1 : tuple, optional
        Second frequency band as (low, high).
    gc_n_lags : int, optional
        Number of lags. Default is 7.
    time_window : tuple, optional
        Time window as (tmin, tmax) in seconds, relative to epoch onset (time 0).
        Only used when avg_over_dim='time'. If provided, the data will first have
        the buffer removed, then be further cropped to this time window before
        computing the connectivity metric. Default is None (use full epoch after
        buffer removal).
    n_jobs : int, optional
        Parallel jobs when ``parallelize=True``. Default is 1; pass ``-1`` on a cluster.

    Returns
    -------
    np.ndarray
        Connectivity results.
    """
    _ensure_connectivity_imports()
    if metric == 'gr_tc':
        raise ValueError('Use the function compute_gc_tr')

    elif metric in ['granger', 'imcoh', 'cacoh']:
        indices = (np.array([np.unique(indices[0]).tolist()]), np.array([np.unique(indices[1]).tolist()]))

    if avg_over_dim == 'epochs':


        if metric == 'amp':
            raise ValueError('Cannot compute amplitude-amplitude coupling over epochs.')
        if metric == 'psi':
            pairwise_connectivity = np.squeeze(phase_slope_index(mne_data,
                                                                    indices=indices,
                                                                    sfreq=mne_data.info['sfreq'],
                                                                    mode='cwt_morlet',
                                                                    fmin=band[0], fmax=band[1],
                                                                    cwt_freqs=freqs,
                                                                    cwt_n_cycles=n_cycles,
                                                                    verbose='warning').get_data()[:, 0])
            # return pairwise_connectivity
        elif metric == 'granger':
            pairwise_connectivity= compute_gc_tr(mne_data=mne_data,
                    band=band,
                    indices=indices,
                    freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
                    n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
                    rank=None,
                    gc_n_lags=gc_n_lags,
                    buf_ms=buf_ms,
                    avg_over_dim='epochs')

        elif metric == 'cacoh':
            pairwise_connectivity = np.abs(np.squeeze(spectral_connectivity_epochs(mne_data,
                                                    indices=indices,
                                                    method=metric,
                                                    sfreq=mne_data.info['sfreq'],
                                                    mode='cwt_morlet',
                                                    fmin=band[0], fmax=band[1], faverage=True,
                                                    cwt_freqs=freqs,
                                                    cwt_n_cycles=n_cycles,
                                                    verbose='ERROR').get_data()))


        else:
            pairwise_connectivity = np.squeeze(spectral_connectivity_epochs(mne_data,
                                                            indices=indices,
                                                            method=metric,
                                                            sfreq=mne_data.info['sfreq'],
                                                            mode='cwt_morlet',
                                                            fmin=band[0], fmax=band[1], faverage=True,
                                                            cwt_freqs=freqs,
                                                            cwt_n_cycles=n_cycles,
                                                            verbose='ERROR').get_data()[:, 0])
        if metric in ['granger', 'imcoh', 'cacoh']:
            # no pairs here: computed over whole multivariate state space
            n_pairs=1
        else:
            n_pairs = len(indices[0])

        if metric not in ['granger', 'imcoh', 'cacoh']:
            if n_pairs == 1:
                # reshape data
                pairwise_connectivity = pairwise_connectivity.reshape((pairwise_connectivity.shape[0], n_pairs))
            # # crop the buffer now:
            pairwise_connectivity = _crop_buffer_seconds(pairwise_connectivity, buf_ms, sfreq=mne_data.info['sfreq'])

        if n_surr > 0:
            surr_mne = make_surrogate_data(mne_data,
                method=surr_method, n_shuffles=n_surr, return_generator=False)

            if parallelize:
                def _process_surrogate_epochs(ns):
                    # print(f'Computing surrogate # {ns} - parallel')
                    surrogate_result = compute_surr_connectivity_epochs(surr_mne[ns], indices, metric, band, freqs, n_cycles, gc_n_lags=gc_n_lags, buf_ms=buf_ms)
                    return surrogate_result

                surrogates = Parallel(n_jobs=n_jobs)(delayed(_process_surrogate_epochs)(ns) for ns in range(n_surr))
                surr_struct = np.stack(surrogates, axis=-1)
            else:
                surr_struct = np.zeros([pairwise_connectivity.shape[0], pairwise_connectivity.shape[1], n_surr]) # allocate space for all the surrogates

                for ns in range(n_surr):
                    if metric == 'psi':
                        surr_conn = np.squeeze(phase_slope_index(surr_mne[ns],
                                                                    indices=indices,
                                                                    sfreq=surr_mne[ns].info['sfreq'],
                                                                    mode='cwt_morlet',
                                                                    fmin=band[0], fmax=band[1],
                                                                    cwt_freqs=freqs,
                                                                    cwt_n_cycles=n_cycles,
                                                                    verbose='warning').get_data()[:, 0])
                    elif metric == 'granger':
                        surr_conn= compute_gc_tr(mne_data=surr_mne[ns],
                            band=band,
                            indices=indices,
                            freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
                            n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
                            rank=None,
                            gc_n_lags=gc_n_lags,
                            buf_ms=buf_ms,
                            avg_over_dim='epochs')

                    else:
                        surr_conn = np.squeeze(spectral_connectivity_epochs(surr_mne[ns],
                                                                        indices=indices,
                                                                        method=metric,
                                                                        sfreq=surr_mne[ns].info['sfreq'],
                                                                        mode='cwt_morlet',
                                                                        fmin=band[0], fmax=band[1], faverage=True,
                                                                        cwt_freqs=freqs,
                                                                        cwt_n_cycles=n_cycles,
                                                                        verbose='ERROR').get_data()[:, 0])
                    if metric != 'granger':
                        if n_pairs == 1:
                            # reshape data
                            surr_conn = surr_conn.reshape((surr_conn.shape[0], n_pairs))
                        # crop the surrogate:
                        surr_conn = _crop_buffer_seconds(surr_conn, buf_ms, sfreq=mne_data.info['sfreq'])

                    surr_struct[:, :, ns] = surr_conn
                    _clear_output(wait=True)

            pairwise_connectivity = _zscore_against_surrogates(
                pairwise_connectivity, surr_struct
            )

    elif avg_over_dim == 'time':
        if metric == 'psi':
            raise ValueError('Cannot compute psi over time.')

        elif metric == 'gcmi':

            # crop the buffer first (returns a cropped copy; does not mutate
            # the caller's mne_data in place):
            mne_data = _crop_buffer_seconds(mne_data, buf_ms)

            # Apply time_window if specified (after buffer removal)
            if time_window is not None:
                mne_data.crop(tmin=time_window[0], tmax=time_window[1])

            pairwise_connectivity = phase_gcmi(mne_data,
                                                indices,
                                                freqs0=band,
                                                freqs1=band1)
            n_pairs = len(indices[0])

            if n_pairs == 1:
                # reshape data
                pairwise_connectivity = pairwise_connectivity.reshape((pairwise_connectivity.shape[0], n_pairs))

            if n_surr > 0:

                surr_mne = make_surrogate_data(mne_data,
                method=surr_method, n_shuffles=n_surr, return_generator=False)

                surr_struct = np.zeros([pairwise_connectivity.shape[0], pairwise_connectivity.shape[1], n_surr]) # allocate space for all the surrogates

                for ns in range(n_surr):

                    surr_conn = phase_gcmi(surr_mne[ns],
                                                    indices,
                                                    freqs0=band,
                                                    freqs1=band1)
                    if n_pairs == 1:
                        # reshape data
                        surr_conn = surr_conn.reshape((surr_conn.shape[0], n_pairs))

                    surr_struct[:, :, ns] = surr_conn
                    _clear_output(wait=True)

                pairwise_connectivity = _zscore_against_surrogates(
                    pairwise_connectivity, surr_struct
                )

        elif metric == 'amp':

            # crop the buffer first (returns a cropped copy; does not mutate
            # the caller's mne_data in place):
            mne_data = _crop_buffer_seconds(mne_data, buf_ms)

            # Apply time_window if specified (after buffer removal)
            if time_window is not None:
                mne_data.crop(tmin=time_window[0], tmax=time_window[1])

            pairwise_connectivity = amp_amp_coupling(mne_data,
                                                     indices,
                                                     freqs0=band,
                                                     freqs1=band1)
            n_pairs = len(indices[0])

            if n_pairs == 1:
                # reshape data
                pairwise_connectivity = pairwise_connectivity.reshape((pairwise_connectivity.shape[0], n_pairs))

            if n_surr > 0:

                surr_mne = make_surrogate_data(mne_data,
                method=surr_method, n_shuffles=n_surr, return_generator=False)


                surr_struct = np.zeros([pairwise_connectivity.shape[0], pairwise_connectivity.shape[1], n_surr]) # allocate space for all the surrogates



                for ns in range(n_surr):

                    surr_conn = amp_amp_coupling(surr_mne[ns],
                                                    indices,
                                                    freqs0=band,
                                                    freqs1=band1)
                    if n_pairs == 1:
                        # reshape data
                        surr_conn = surr_conn.reshape((surr_conn.shape[0], n_pairs))

                    surr_struct[:, :, ns] = surr_conn
                    _clear_output(wait=True)

                pairwise_connectivity = _zscore_against_surrogates(
                    pairwise_connectivity, surr_struct
                )
        else:
            # Apply time_window if specified - crop to include buffer + time window
            # The buffer will be handled by padding in spectral_connectivity_time
            # or by buf_ms in compute_gc_tr
            if time_window is not None:
                # Convert buf_ms to seconds for cropping
                buf_s_start, buf_s_end = _crop_buffer_seconds(None, buf_ms)
                crop_tmin = time_window[0] - buf_s_start
                crop_tmax = time_window[1] + buf_s_end
                mne_data = mne_data.copy()
                mne_data.crop(tmin=crop_tmin, tmax=crop_tmax)

            if metric == 'granger':

                pairwise_connectivity = compute_gc_tr(mne_data=mne_data,
                            band=band,
                            indices=indices,
                            freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
                            n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
                            rank=None,
                            gc_n_lags=gc_n_lags,
                            buf_ms=buf_ms,
                            avg_over_dim='time')
            else:
                pairwise_connectivity = np.squeeze(spectral_connectivity_time(data=mne_data,
                                                    freqs=freqs[(freqs>=band[0]) & (freqs<=band[1])],
                                                    average=False,
                                                    indices=indices,
                                                    method=metric,
                                                    sfreq=mne_data.info['sfreq'],
                                                    mode='cwt_morlet',
                                                    fmin=band[0], fmax=band[1], faverage=True,
                                                    padding=(buf_ms / 1000),
                                                    n_cycles=n_cycles[(freqs>=band[0]) & (freqs<=band[1])],
                                                    rank=None,
                                                    gc_n_lags=gc_n_lags,
                                                    verbose='ERROR').get_data())
                # This returns an array of shape (n_events, n_pairs)
                # where n_pairs is the number of pairs of channels in indices
                # and n_events is the number of events in the data


            if metric in ['granger', 'imcoh', 'cacoh']:
                # no pairs here: computed over whole multivariate state space
                n_pairs=1
            else:
                n_pairs = len(indices[0])

            if n_pairs == 1:
                # reshape data
                pairwise_connectivity = pairwise_connectivity.reshape((pairwise_connectivity.shape[0], n_pairs))

            if n_surr > 0:
                surr_mne = make_surrogate_data(mne_data,
                    method=surr_method, n_shuffles=n_surr, return_generator=False)

                if parallelize:
                    def _process_surrogate_time(ns):
                        # print(f'Computing surrogate # {ns} - parallel')
                        surrogate_result = compute_surr_connectivity_time(surr_mne[ns], indices, metric, band, freqs, n_cycles, buf_ms, gc_n_lags=gc_n_lags, rng_seed=ns)
                        return surrogate_result

                    surrogates = Parallel(n_jobs=n_jobs)(delayed(_process_surrogate_time)(ns) for ns in range(n_surr))
                    surr_struct = np.stack(surrogates, axis=-1)
                else:
                    surr_struct = np.zeros([pairwise_connectivity.shape[0], pairwise_connectivity.shape[1], n_surr]) # allocate space for all the surrogates

                    for ns in range(n_surr):
                        # Reuse compute_surr_connectivity_time so the serial path
                        # branches on metric == 'granger' (-> compute_gc_tr) exactly
                        # like the parallel path above, instead of always calling
                        # spectral_connectivity_time directly regardless of metric.
                        surr_conn = compute_surr_connectivity_time(surr_mne[ns], indices, metric, band, freqs, n_cycles, buf_ms, gc_n_lags=gc_n_lags, rng_seed=ns)

                        if n_pairs == 1:
                            # reshape data
                            surr_conn = surr_conn.reshape((surr_conn.shape[0], n_pairs))

                        surr_struct[:, :, ns] = surr_conn
                        _clear_output(wait=True)

                pairwise_connectivity = _zscore_against_surrogates(
                    pairwise_connectivity, surr_struct
                )

    return pairwise_connectivity



########################################################################################


"""
BOSC (Better Oscillation Detection) function library
Rewritten from MATLAB to Python by Julian Q. Kosciessa

The original license information follows:
---
This file is part of the Better OSCillation detection (BOSC) library.

The BOSC library is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

The BOSC library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Foobar.  If not, see <http://www.gnu.org/licenses/>.

Copyright 2010 Jeremy B. Caplan, Adam M. Hughes, Tara A. Whitten
and Clayton T. Dickson.
---
"""

def BOSC_tf(eegsignal: np.ndarray, F: np.ndarray, Fsample: float, wavenumber: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute BOSC time-frequency matrix.

    Parameters
    ----------
    eegsignal : np.ndarray
        LFP signal.
    F : np.ndarray
        Frequency range.
    Fsample : float
        Sampling frequency.
    wavenumber : float
        Morlet wavelet wavenumber.

    Returns
    -------
    tuple
        Tuple containing (B, T, F).
    """

    st=1./(2*np.pi*(F/wavenumber))
    A=1./np.sqrt(st*np.sqrt(np.pi))
    # initialize the time-frequency matrix
    B = np.zeros((len(F),len(eegsignal)))
    B[:] = np.nan
    # loop through sampled frequencies
    for f in range(len(F)):
        #print(f)
        t=np.arange(-3.6*st[f],(3.6*st[f]),1/Fsample)
        # define Morlet wavelet
        m=A[f]*np.exp(-t**2/(2*st[f]**2))*np.exp(1j*2*np.pi*F[f]*t)
        y=np.convolve(eegsignal,m, 'full')
        y=abs(y)**2
        B[f,:]=y[np.arange(int(np.ceil(len(m)/2))-1, len(y)-int(np.floor(len(m)/2)), 1)]
        T=np.arange(1,len(eegsignal)+1,1)/Fsample
    return B, T, F


def BOSC_detect(b: np.ndarray, powthresh: float, durthresh: float, Fsample: float) -> np.ndarray:
    """Detect oscillations using BOSC.

    Parameters
    ----------
    b : np.ndarray
        Power timecourse.
    powthresh : float
        Power threshold.
    durthresh : float
        Duration threshold.
    Fsample : float
        Sampling frequency.

    Returns
    -------
    np.ndarray
        Binary detection vector.
    """

    # number of time points
    nT=len(b)
    #t=np.arange(1,nT+1,1)/Fsample

    # Step 1: power threshold
    x=b>powthresh
    # we have to turn the boolean to numeric
    x = np.array(list(map(int, x)))
    # show the +1 and -1 edges
    dx=np.diff(x)
    if np.size(np.where(dx==1))!=0:
        pos=np.where(dx==1)[0]+1
        #pos = pos[0]
    else:
        pos = []
    if np.size(np.where(dx==-1))!=0:
        neg=np.where(dx==-1)[0]+1
        #neg = neg[0]
    else:
        neg = []

    # now do all the special cases to handle the edges
    detected=np.zeros(b.shape)
    if not any(pos) and not any(neg):
        # either all time points are rhythmic or none
        if all(x==1):
            H = np.array([[0],[nT]])
        elif all(x==0):
            H = np.array([])
    elif not any(pos):
        # i.e., starts on an episode, then stops
        H = np.array([[0],neg])
        #np.concatenate(([1],neg), axis=0)
    elif not any(neg):
        # starts, then ends on an ep.
        H = np.array([pos,[nT]])
        #np.concatenate((pos,[nT]), axis=0)
    else:
        # special-case, create the H double-vector
        if pos[0]>neg[0]:
            # we start with an episode
            pos = np.append(0,pos)
        if neg[-1]<pos[-1]:
            # we end with an episode
            neg = np.append(neg,nT)
        # NOTE: by this time, length(pos)==length(neg), necessarily
        H = np.array([pos,neg])
        #np.concatenate((pos,neg), axis=0)

    if H.shape[0]>0:
        # more than one "hole"
        # find epochs lasting longer than minNcycles*period
        goodep=H[1,]-H[0,]>=durthresh
        if not any(goodep):
            H = []
        else:
            H = H[:,goodep.nonzero()][:,0]
            # mark detected episode on the detected vector
            for h in range(H.shape[1]):
                detected[np.arange(H[0][h], H[1][h],1)]=1

    # ensure that outputs are integer
    detected = np.array(list(map(int, detected)))
    return detected

def eBOSC_getThresholds(cfg_eBOSC: dict, TFR: np.ndarray, eBOSC: dict) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Estimate static duration and power thresholds.

    Parameters
    ----------
    cfg_eBOSC : dict
        Configuration dictionary.
    TFR : np.ndarray
        Time-frequency matrix.
    eBOSC : dict
        eBOSC output structure.

    Returns
    -------
    tuple
        Tuple containing (eBOSC, pt, dt).
    """

    # concatenate power estimates in time across trials of interest

    trial2extract = cfg_eBOSC['trial_background']
    # remove BGpad at beginning and end to avoid edge artifacts
    time2extract = np.arange(cfg_eBOSC['pad.background_sample'], TFR.shape[2]-cfg_eBOSC['pad.background_sample'],1)
    # index both trial and time dimension simultaneously
    TFR = TFR[np.ix_(trial2extract,range(TFR.shape[1]),time2extract)]
    # concatenate trials in time dimension: permute dimensions, then reshape
    TFR_t = np.transpose(TFR, [1,2,0])
    BG = TFR_t.reshape(TFR_t.shape[0],TFR_t.shape[1]*TFR_t.shape[2])
    del TFR_t, trial2extract, time2extract
    # plt.imshow(BG[:,0:100], extent=[0, 1, 0, 1])

    # if frequency ranges should be exluded to reduce the influence of
    # rhythmic peaks on the estimation of the linear background, the
    # following section removes these specified ranges
    freqKeep = np.ones(cfg_eBOSC['F'].shape, dtype=bool)
    # allow for no peak removal
    if cfg_eBOSC['threshold.excludePeak'].size == 0:
        print("NOT removing frequency peaks from the background")
    else:
        print("Removing frequency peaks from the background")
        # n-dimensional arrays allow for the removal of multiple peaks
        for indExFreq in range(cfg_eBOSC['threshold.excludePeak'].shape[0]):
            # find empirical peak in specified range
            freqInd1 = np.where(cfg_eBOSC['F'] >= cfg_eBOSC['threshold.excludePeak'][indExFreq,0])[0][0]
            freqInd2 = np.where(cfg_eBOSC['F'] <= cfg_eBOSC['threshold.excludePeak'][indExFreq,1])[-1][-1]
            freqidx = np.arange(freqInd1,freqInd2+1)
            meanbg_within_range = list(BG[freqidx,:].mean(1))
            indPos = meanbg_within_range.index(max(meanbg_within_range))
            indPos = freqidx[indPos]
            # approximate wavelet extension in frequency domain
            # note: we do not remove the specified range, but the FWHM
            # around the empirical peak
            LowFreq = cfg_eBOSC['F'][indPos]-(((2/cfg_eBOSC['wavenumber'])*cfg_eBOSC['F'][indPos])/2)
            UpFreq = cfg_eBOSC['F'][indPos]+(((2/cfg_eBOSC['wavenumber'])*cfg_eBOSC['F'][indPos])/2)
            # index power estimates within the above range to remove from BG fit
            freqKeep[np.logical_and(cfg_eBOSC['F'] >= LowFreq, cfg_eBOSC['F'] <= UpFreq)] = False

    fitInput = {}
    fitInput['f_'] = cfg_eBOSC['F'][freqKeep]
    fitInput['BG_'] = BG[freqKeep, :]

    dataForBG = np.log10(fitInput['BG_']).mean(1)

    # perform the robust linear fit, only including putatively aperiodic components (i.e., peak exclusion)
    # replicate TukeyBiweight from MATLABs robustfit function
    exog = np.log10(fitInput['f_'])
    exog = sm.add_constant(exog)
    endog = dataForBG
    rlm_model = sm.RLM(endog, exog, M=sm.robust.norms.TukeyBiweight())
    rlm_results = rlm_model.fit()
    # MATLAB: b = robustfit(np.log10(fitInput['f_']),dataForBG)
    pv = np.zeros(2)
    pv[0] = rlm_results.params[1]
    pv[1] = rlm_results.params[0]
    mp = 10**(np.polyval(pv,np.log10(cfg_eBOSC['F'])))

    # compute eBOSC power (pt) and duration (dt) thresholds:
    # power threshold is based on a chi-square distribution with df=2 and mean as estimated above
    pt=chi2.ppf(cfg_eBOSC['threshold.percentile'],2)*mp/2
    # duration threshold is the specified number of cycles, so it scales with frequency
    dt=(cfg_eBOSC['threshold.duration']*cfg_eBOSC['fsample']/cfg_eBOSC['F'])
    dt=np.transpose(dt, [1,0])

    # save multiple time-invariant estimates that could be of interest:
    # overall wavelet power spectrum (NOT only background)
    time2encode = np.arange(cfg_eBOSC['pad.total_sample'], BG.shape[1]-cfg_eBOSC['pad.total_sample'],1)
    eBOSC['static.bg_pow'].loc[cfg_eBOSC['tmp_channel'],:] = BG[:,time2encode].mean(1)
    # eBOSC[cfg_eBOSC['tmp_channelID']] = {'static.bg_pow': BG[:,time2encode].mean(1)}
    # log10-transformed wavelet power spectrum (NOT only background)
    eBOSC['static.bg_log10_pow'].loc[cfg_eBOSC['tmp_channel'],:] = np.log10(BG[:,time2encode]).mean(1)
    # intercept and slope parameters of the robust linear 1/f fit (log-log)
    eBOSC['static.pv'].loc[cfg_eBOSC['tmp_channel'],:] = pv
    # linear background power at each estimated frequency
    eBOSC['static.mp'].loc[cfg_eBOSC['tmp_channel'],:] = mp
    # statistical power threshold
    eBOSC['static.pt'].loc[cfg_eBOSC['tmp_channel'],:] = pt

    return eBOSC, pt, dt

def eBOSC_episode_sparsefreq(cfg_eBOSC: dict, detected: np.ndarray, TFR: np.ndarray) -> np.ndarray:
    """Sparsen detected matrix along frequency dimension.

    Parameters
    ----------
    cfg_eBOSC : dict
        Configuration dictionary.
    detected : np.ndarray
        Detected matrix.
    TFR : np.ndarray
        Time-frequency matrix.

    Returns
    -------
    np.ndarray
        Sparsed detected matrix.
    """
    # print('Creating sparse detected matrix ...')

    freqWidth = (2/cfg_eBOSC['wavenumber'])*cfg_eBOSC['F']
    lowFreq = cfg_eBOSC['F']-(freqWidth/2)
    highFreq = cfg_eBOSC['F']+(freqWidth/2)
    # %% define range for each frequency across which max. is detected
    fmat = np.zeros([cfg_eBOSC['F'].shape[0],3])
    for [indF,valF] in enumerate(cfg_eBOSC['F']):
        #print(indF)
        lastVal = np.where(cfg_eBOSC['F']<=lowFreq[indF])[0]
        if len(lastVal)>0:
            # first freq falling into range
            fmat[indF,0] = lastVal[-1]+1
        else:
            fmat[indF,0] = 0
        firstVal = np.where(cfg_eBOSC['F']>=highFreq[indF])[0]
        if len(firstVal)>0:
            # last freq falling into range
            fmat[indF,2] = firstVal[0]-1
        else:
            fmat[indF,2] = cfg_eBOSC['F'].shape[0]-1
    fmat[:,1] = np.arange(0, cfg_eBOSC['F'].shape[0],1)
    del indF
    range_cur = np.diff(fmat, axis=1)
    range_cur = [int(np.max(range_cur[:,0])), int(np.max(range_cur[:,1]))]
    # %% perform the actual search
    # initialize variables
    # append frequency search space (i.e. range at both ends. first index refers to lower range
    c1 = np.zeros([int(range_cur[0]),TFR.shape[1]])
    c2 = TFR*detected
    c3 = np.zeros([int(range_cur[1]),TFR.shape[1]])
    tmp_B = np.concatenate([c1, c2, c3])
    del c1,c2,c3
    # preallocate matrix (incl. padding , which will be removed)
    detected = np.zeros(tmp_B.shape)
    # loop across frequencies. note that indexing respects the appended segments
    freqs_to_search = np.arange(int(range_cur[0]), int(tmp_B.shape[0]-range_cur[1]),1)
    for f in freqs_to_search:
        # encode detected positions where power is higher than in LOWER and HIGHER ranges
        range1 = [f+np.arange(1,int(range_cur[1])+1)][0]
        range2 = [f-np.arange(1,int(range_cur[0])+1)][0]
        ranges = np.concatenate([range1,range2])
        detected[f,:] = np.logical_and(tmp_B[f,:] != 0, np.min(tmp_B[f,:] >= tmp_B[ranges,:],axis=0))
    # only retain data without padded zeros
    detected = detected[freqs_to_search,:]
    return detected

def eBOSC_episode_postproc_fwhm(cfg_eBOSC: dict, episodes: dict, TFR: np.ndarray) -> Tuple[dict, np.ndarray]:
    """Perform post-processing of episodes using FWHM correction.

    This function performs post-processing of input episodes by checking
    whether 'detected' time points can trivially be explained by the FWHM of
    the wavelet used in the time-frequency transform.

    Parameters
    ----------
    cfg_eBOSC : dict
        Configuration dictionary with eBOSC field.
    episodes : dict
        Table of episodes.
    TFR : np.ndarray
        Time-frequency matrix.

    Returns
    -------
    tuple
        Tuple containing (episodes_new, detected_new).
    """

    print("Applying FWHM post-processing ...")

    # re-initialize detected_new (for post-proc results)
    detected_new = np.zeros(TFR.shape)
    # initialize new dictionary to save results in
    episodesTable = {}
    for entry in episodes:
        episodesTable[entry] = []

    for e in range(len(episodes['Trial'])):
        # get temporary frequency vector
        f_ = episodes['Frequency'][e]
        f_unique = np.unique(f_)
        # find index within minor tolerance (float arrays)
        f_ind_unique = np.where(np.abs(cfg_eBOSC['F'][:,None] - f_unique) < 1e-5)
        f_ind_unique = f_ind_unique[0]
        # get temporary amplitude vector
        a_ = episodes['Power'][e]
        # location in time with reference to matrix TFR
        t_ind = int(np.arange(episodes['ColID'][e][0], episodes['ColID'][e][-1]+1))
        # initiate bias matrix (only requires to encode frequencies occuring within episode)
        biasMat = np.zeros([len(f_unique),len(a_)])

        for tp in range(len(a_)):
            # The FWHM correction is done independently at each
            # frequency. To accomplish this, we actually reference
            # to the original data in the TF matrix.
            # search within frequencies that occur within the episode
            for f in range(len(f_unique)):
                # create wavelet with center frequency and amplitude at time point
                st=1/(2*np.pi*(f_unique/cfg_eBOSC['wavenumber']))
                step_size = 1/cfg_eBOSC['fsample']
                t=np.arange(-3.6*st[f],3.6*st[f]+step_size,step_size)
                wave = np.exp(-t**2/(2*st[f]**2))*np.exp(1j*2*np.pi*f_unique[f]*t)
                if cfg_eBOSC['postproc.effSignal'] == 'all':
                    # Morlet wavelet with amplitude-power threshold modulation
                    m = TFR[f_ind_unique[f], int(t_ind[tp])]*wave
                elif cfg_eBOSC['postproc.effSignal'] == 'PT':
                    m = (TFR[f_ind_unique[f], int(t_ind[tp])]-
                         cfg_eBOSC['tmp.pt'][f_ind_unique[f]])*wave
                # amplitude of wavelet
                wl_a = abs(m)
                maxval = max(wl_a)
                maxloc = np.where(np.abs(wl_a[:,None] - maxval) < 1e-5)[0][0]
                index_fwhm = np.where(wl_a>= maxval/2)[0][0]
                # amplitude at fwhm, freq
                fwhm_a = wl_a[index_fwhm]
                if cfg_eBOSC['postproc.effSignal'] =='PT':
                    # re-add power threshold
                    fwhm_a = fwhm_a+cfg_eBOSC['tmp.pt'][f_ind_unique[f]]
                correctionDist = maxloc-index_fwhm
                # extract FWHM amplitude of frequency- and amplitude-specific wavelet
                # check that lower fwhm is part of signal
                if tp-correctionDist >= 0:
                    # and that existing value is lower than update
                    if biasMat[f,tp-correctionDist] < fwhm_a:
                        biasMat[f,tp-correctionDist] = fwhm_a
                # check that upper fwhm is part of signal
                if tp+correctionDist+1 <= biasMat.shape[1]:
                    # and that existing value is lower than update
                    if biasMat[f,tp+correctionDist] < fwhm_a:
                        biasMat[f,tp+correctionDist] = fwhm_a

        # plt.imshow(biasMat, extent=[0, 1, 0, 1])

        # retain only those points that are larger than the FWHM
        aMat_retain = np.zeros(biasMat.shape)
        indFreqs = np.where(np.abs(f_[:,None] - f_unique) < 1e-5)
        indFreqs = indFreqs[1]
        for indF in range(len(f_unique)):
            aMat_retain[indF,np.where(indFreqs == indF)[0]] = np.transpose(a_[indFreqs == indF])
        # anything that is lower than the convolved wavelet is removed
        aMat_retain[aMat_retain <= biasMat] = 0

        # identify which time points to retain and discard
        # Options: only correct at signal edge; correct within entire signal
        keep = aMat_retain.mean(0)>0
        keep = keep>0
        if cfg_eBOSC['postproc.edgeOnly'] == 'yes':
            keepEdgeRemovalOnly = np.zeros([len(keep)],dtype=bool)
            keepEdgeRemovalOnly[np.arange(np.where(keep==1)[0][0],np.where(keep==1)[0][-1]+1)] = True
            keep = keepEdgeRemovalOnly
            del keepEdgeRemovalOnly

        # get new episodes
        keep = np.concatenate(([0], keep, [0]))
        d_keep = np.diff(keep.astype(float))

        if max(d_keep) == 1 and min(d_keep) == -1:
            # start and end indices
            ind_epsd_begin = np.where(d_keep == 1)[0]
            ind_epsd_end = np.where(d_keep == -1)[0]-1
            for i in range(len(ind_epsd_begin)):
                # check for passing the duration requirement
                # get average frequency
                tmp_col = np.arange(ind_epsd_begin[i],ind_epsd_end[i]+1)
                avg_frq = np.mean(f_[tmp_col])
                # match to closest frequency
                [tmp_a, indF] = find_nearest_value(cfg_eBOSC['F'], avg_frq)
                # check number of data points to fulfill number of cycles criterion
                num_pnt = np.floor((cfg_eBOSC['fsample']/ avg_frq) * int(np.reshape(cfg_eBOSC['threshold.duration'],[-1,1])[indF]))
                # if duration criterion remains fulfilled, encode in table
                if len(tmp_col) >= num_pnt:
                    # update all data in table with new episode limits
                    episodesTable['RowID'].append(episodes['RowID'][e][tmp_col])
                    episodesTable['ColID'].append([t_ind[tmp_col[0]], t_ind[tmp_col[-1]]])
                    episodesTable['Frequency'].append(f_[tmp_col])
                    episodesTable['FrequencyMean'].append(np.mean(episodesTable['Frequency'][-1]))
                    episodesTable['Power'].append(a_[tmp_col])
                    episodesTable['PowerMean'].append(np.mean(episodesTable['Power'][-1]))
                    episodesTable['DurationS'].append(np.diff(episodesTable['ColID'][-1])[0] / cfg_eBOSC['fsample'])
                    episodesTable['DurationC'].append(episodesTable['DurationS'][-1] * episodesTable['FrequencyMean'][-1])
                    episodesTable['Trial'].append(cfg_eBOSC['tmp_trial'])
                    episodesTable['Channel'].append(cfg_eBOSC['tmp_channel'])
                    episodesTable['Onset'].append(cfg_eBOSC['time.time_tfr'][int(episodesTable['ColID'][-1][0])])
                    episodesTable['Offset'].append(cfg_eBOSC['time.time_tfr'][int(episodesTable['ColID'][-1][-1])])
                    episodesTable['SNR'].append(episodes['SNR'][e][tmp_col])
                    episodesTable['SNRMean'].append(np.mean(episodesTable['SNR'][-1]))
                    # set all detected points to one in binary detected matrix
                    detected_new[episodesTable['RowID'][-1],t_ind[tmp_col]] = 1

    # plt.imshow(detected_new, extent=[0, 1, 0, 1])
    # return post-processed episode dictionary and updated binary detected matrix
    return episodesTable, detected_new

def eBOSC_episode_postproc_maxbias(cfg_eBOSC: dict, episodes: dict, TFR: np.ndarray) -> Tuple[dict, np.ndarray]:
    """Perform post-processing of episodes using maxbias correction.

    This function performs post-processing of input episodes by checking
    whether 'detected' time points can be explained by the simulated extension of
    the wavelet used in the time-frequency transform.

    This method works as follows: we estimate the bias introduced by
    wavelet convolution. The bias is represented by the amplitudes
    estimated for the zero-shouldered signal (i.e. for which no real
    data was initially available). The influence of episodic
    amplitudes on neighboring time points is assessed by scaling each
    time point's amplitude with the last 'rhythmic simulated time
    point', i.e. the first time wavelet amplitude in the simulated
    rhythmic time points. At this time point the 'bias' is maximal,
    although more precisely, this amplitude does not represent a
    bias per se.

    Parameters
    ----------
    cfg_eBOSC : dict
        Configuration dictionary with eBOSC field.
    episodes : dict
        Table of episodes.
    TFR : np.ndarray
        Time-frequency matrix.

    Returns
    -------
    tuple
        Tuple containing (episodes_new, detected_new).
    """

    print("Applying maxbias post-processing ...")

    # re-initialize detected_new (for post-proc results)
    N_freq = TFR.shape[0]
    N_tp = TFR.shape[1]
    detected_new = np.zeros([N_freq, N_tp])
    # initialize new dictionary to save results in
    # this is required as episodes may split, thus needing novel entries
    episodesTable = {}
    for entry in episodes:
        episodesTable[entry] = []

    # generate "bias" matrix
    # the logic here is as follows: we take a sinusoid, zero-pad it, and get the TFR
    # the bias is the tfr power produced for the padding (where power should be zero)
    B_bias = np.zeros([len(cfg_eBOSC['F']),len(cfg_eBOSC['F']),2*N_tp+1])
    amp_max = np.zeros([len(cfg_eBOSC['F']), len(cfg_eBOSC['F'])])
    for f in range(len(cfg_eBOSC['F'])):
        # temporary time vector and signal
        step_size = 1/cfg_eBOSC['fsample']
        time = np.arange(step_size, 1/cfg_eBOSC['F'][f]+step_size,step_size)
        tmp_sig = np.cos(time*2*np.pi*cfg_eBOSC['F'][f])*-1+1
        # signal for time-frequency analysis
        signal = np.concatenate((np.zeros([N_tp]), tmp_sig, np.zeros([N_tp])))
        [tmp_bias_mat, tmp_time, tmp_freq] = BOSC_tf(signal,cfg_eBOSC['F'],cfg_eBOSC['fsample'],cfg_eBOSC['wavenumber'])
        # bias matrix
        points_begin = np.arange(0,N_tp+1)
        points_end = np.arange(N_tp,B_bias.shape[2]+1)
        # for some reason, we have to transpose the matrix here, as the submatrix dimension order changes???
        B_bias[f,:,points_begin] = np.transpose(tmp_bias_mat[:,points_begin])
        B_bias[f,:,points_end] = np.transpose(np.fliplr(tmp_bias_mat[:,points_begin]))
        # maximum amplitude
        amp_max[f,:] = B_bias[f,:,:].max(1)
        # plt.imshow(amp_max, extent=[0, 1, 0, 1])

    # midpoint index
    ind_mid = N_tp+1
    # loop episodes
    for e in range(len(episodes['Trial'])):
        # get temporary frequency vector
        f_ = episodes['Frequency'][e]
        # get temporary amplitude vector
        a_ = episodes['Power'][e]
        m_ = np.zeros([len(a_),len(a_)])
        # location in time with reference to matrix TFR
        t_ind = np.arange(int(episodes['ColID'][e][0]),int(episodes['ColID'][e][-1]+1))
        # indices of time points' frequencies within "bias" matrix
        f_vec = episodes['RowID'][e]
        # figure; hold on;
        for tp in range(len(a_)):
            # index of current point's frequency within "bias" matrix
            ind_f = f_vec[tp]
            # get bias vector that varies with frequency of the
            # timepoints in the episode
            temporalBiasIndices = np.arange(ind_mid+1-tp,ind_mid+len(a_)-tp+1)
            ind1 = numpy.matlib.repmat(ind_f,len(f_vec),1)
            ind2 = np.reshape(f_vec,[-1,1])
            ind3 = np.reshape(temporalBiasIndices,[-1,1])
            indices = np.ravel_multi_index([ind1, ind2, ind3],
                                           dims = B_bias.shape, order = 'C')
            tmp_biasVec = B_bias.flatten('C')[indices]
            # temporary "bias" vector (frequency-varying)
            if cfg_eBOSC['postproc.effSignal'] == 'all':
                tmp_bias = ((tmp_biasVec/np.reshape(amp_max[ind_f,f_vec],[-1,1]))*a_[tp])
            elif cfg_eBOSC['postproc.effSignal'] == 'PT':
                tmp_bias = ((tmp_biasVec/np.reshape(amp_max[ind_f,f_vec],[-1,1]))*
                            (a_[tp]-cfg_eBOSC['tmp.pt'][ind_f])) + cfg_eBOSC['tmp.pt'][ind_f]
            # compare to data
            m_[tp,:] = np.transpose(a_ >= tmp_bias)
            #plot(a_', 'k'); hold on; plot(tmp_bias, 'r');

        # identify which time points to retain and discard
        # Options: only correct at signal edge; correct within entire signal
        keep = m_.sum(0) == len(a_)
        if cfg_eBOSC['postproc.edgeOnly'] == 'yes':
            # keep everything that would be kept within the vector,
            # no removal within episode except for edges possible
            keepEdgeRemovalOnly = np.zeros([len(keep)],dtype=bool)
            keepEdgeRemovalOnly[np.arange(np.where(keep==1)[0][0],np.where(keep==1)[0][-1]+1)] = True
            keep = keepEdgeRemovalOnly
            del keepEdgeRemovalOnly

        # get new episodes
        keep = np.concatenate(([0], keep, [0]))
        d_keep = np.diff(keep.astype(float))

        if max(d_keep) == 1 and min(d_keep) == -1:
            # start and end indices
            ind_epsd_begin = np.where(d_keep == 1)[0]
            ind_epsd_end = np.where(d_keep == -1)[0]-1
            for i in range(len(ind_epsd_begin)):
                # check for passing the duration requirement
                # get average frequency
                tmp_col = np.arange(ind_epsd_begin[i],ind_epsd_end[i]+1)
                avg_frq = np.mean(f_[tmp_col])
                # match to closest frequency
                [tmp_a, indF] = find_nearest_value(cfg_eBOSC['F'], avg_frq)
                # check number of data points to fulfill number of cycles criterion
                num_pnt = np.floor((cfg_eBOSC['fsample']/ avg_frq) * int(np.reshape(cfg_eBOSC['threshold.duration'],[-1,1])[indF]))
                # if duration criterion remains fulfilled, encode in table
                if len(tmp_col) >= num_pnt:
                    # update all data in table with new episode limits
                    episodesTable['RowID'].append(episodes['RowID'][e][tmp_col])
                    episodesTable['ColID'].append([t_ind[tmp_col[0]], t_ind[tmp_col[-1]]])
                    episodesTable['Frequency'].append(f_[tmp_col])
                    episodesTable['FrequencyMean'].append(np.mean(episodesTable['Frequency'][-1]))
                    episodesTable['Power'].append(a_[tmp_col])
                    episodesTable['PowerMean'].append(np.mean(episodesTable['Power'][-1]))
                    episodesTable['DurationS'].append(np.diff(episodesTable['ColID'][-1])[0] / cfg_eBOSC['fsample'])
                    episodesTable['DurationC'].append(episodesTable['DurationS'][-1] * episodesTable['FrequencyMean'][-1])
                    episodesTable['Trial'].append(cfg_eBOSC['tmp_trial'])
                    episodesTable['Channel'].append(cfg_eBOSC['tmp_channel'])
                    episodesTable['Onset'].append(cfg_eBOSC['time.time_tfr'][int(episodesTable['ColID'][-1][0])])
                    episodesTable['Offset'].append(cfg_eBOSC['time.time_tfr'][int(episodesTable['ColID'][-1][-1])])
                    episodesTable['SNR'].append(episodes['SNR'][e][tmp_col])
                    episodesTable['SNRMean'].append(np.mean(episodesTable['SNR'][-1]))
                    # set all detected points to one in binary detected matrix
                    detected_new[episodesTable['RowID'][-1],t_ind[tmp_col]] = 1
    # return post-processed episode dictionary and updated binary detected matrix
    return episodesTable, detected_new

def eBOSC_episode_rm_shoulder(cfg_eBOSC: dict, detected1: np.ndarray, episodes: dict):
    """Remove episode parts in trial shoulders.

    Parameters
    ----------
    cfg_eBOSC : dict
        Configuration dictionary.
    detected1 : np.ndarray
        Detected matrix.
    episodes : dict
        Episodes dictionary.

    Returns
    -------
    dict
        Updated episodes dictionary.
    """

    print("Removing padding from detected episodes")

    ind1 = cfg_eBOSC['pad.detection_sample']
    ind2 = detected1.shape[1] - cfg_eBOSC['pad.detection_sample']
    rmv = []
    for j in range(len(episodes['Trial'])):
        # get time points of current episode
        tmp_col = np.arange(episodes['ColID'][j][0],episodes['ColID'][j][1]+1)
        # find time points that fall inside the padding (i.e. on- and offset)
        ex = np.where(np.logical_or(tmp_col < ind1, tmp_col >= ind2))[0]
        # remove padded time points from episodes
        tmp_col = np.delete(tmp_col, ex)
        episodes['RowID'][j] = np.delete(episodes['RowID'][j], ex)
        episodes['Power'][j] = np.delete(episodes['Power'][j], ex)
        episodes['Frequency'][j] = np.delete(episodes['Frequency'][j], ex)
        episodes['SNR'][j] = np.delete(episodes['SNR'][j], ex)
        # if nothing remains of episode: retain for later deletion
        if len(tmp_col)==0:
            rmv.append(j)
        else:
            # shift onset according to padding
            # Important: new col index is indexing w.r.t. to matrix AFTER
            # detected padding is removed!
            tmp_col = tmp_col - ind1
            episodes['ColID'][j] = [tmp_col[0], tmp_col[-1]]
            # re-compute mean frequency
            episodes['FrequencyMean'][j] = np.mean(episodes['Frequency'][j])
            # re-compute mean amplitude
            episodes['PowerMean'][j] = np.mean(episodes['Power'][j])
            # re-compute mean SNR
            episodes['SNRMean'][j] = np.mean(episodes['SNR'][j])
            # re-compute duration
            episodes['DurationS'][j] = np.diff(episodes['ColID'][j])[0] / cfg_eBOSC['fsample']
            episodes['DurationC'][j] = episodes['DurationS'][j] * episodes['FrequencyMean'][j]
            # update absolute on-/offsets (should remain the same)
            episodes['Onset'][j] = cfg_eBOSC['time.time_det'][int(episodes['ColID'][j][0])]
            episodes['Offset'][j] = cfg_eBOSC['time.time_det'][int(episodes['ColID'][j][-1])]
    # remove now empty episodes from table
    for entry in episodes:
        # https://stackoverflow.com/questions/21032034/deleting-multiple-indexes-from-a-list-at-once-python
        episodes[entry] = [v for i, v in enumerate(episodes[entry]) if i not in rmv]
    return episodes

def eBOSC_episode_create(cfg_eBOSC: dict, TFR: np.ndarray, detected: np.ndarray, eBOSC: dict) -> Tuple[dict, np.ndarray]:
    """Create continuous rhythmic episodes and control for wavelet parameter impact.

    This function creates continuous rhythmic "episodes" and attempts to control for the impact of wavelet parameters.
    Time-frequency points that best represent neural rhythms are identified by
    heuristically removing temporal and frequency leakage.

    Frequency leakage: at each frequency x time point, power has to exceed neighboring frequencies.
    Then it is checked whether the detected time-frequency points belong to
    a continuous episode for which (1) the frequency maximally changes by
    +/- n steps (cfg.eBOSC.fstp) from on time point to the next and (2) that is at
    least as long as n number of cycles (cfg.eBOSC.threshold.duration) of the average freqency
    of that episode (a priori duration threshold).

    Temporal leakage: The impact of the amplitude at each time point within a rhythmic episode on previous
    and following time points is tested with the goal to exclude supra-threshold time
    points that are due to the wavelet extension in time.

    Parameters
    ----------
    cfg_eBOSC : dict
        Configuration structure with eBOSC field.
    TFR : np.ndarray
        Time-frequency matrix (excl. WLpadding).
    detected : np.ndarray
        Detected oscillations in TFR (based on power and duration threshold).
    eBOSC : dict
        Main eBOSC output structure; necessary to read in
        prior eBOSC.episodes if they exist in a loop.

    Returns
    -------
    tuple
        Tuple containing (episodesTable, detected_new).
        episodesTable contains:
            - Trial: trial index (corresponds to cfg.eBOSC.trial)
            - Channel: channel index
            - FrequencyMean: mean frequency of episode (Hz)
            - DurationS: episode duration (in sec)
            - DurationC: episode duration (in cycles, based on mean frequency)
            - PowerMean: mean amplitude of amplitude
            - Onset: episode onset in s
            - Offset: episode offset in s
            - Power: (list) time-resolved wavelet-based amplitude estimates during episode
            - Frequency: (list) time-resolved wavelet-based frequency
            - RowID: (list) row index (frequency dimension)
            - ColID: (list) column index (time dimension)
            - SNR: (list) time-resolved signal-to-noise ratio
            - SNRMean: mean signal-to-noise ratio
    """

    # initialize dictionary to save results in
    episodesTable = {}
    episodesTable['RowID'] = []
    episodesTable['ColID'] = []
    episodesTable['Frequency'] = []
    episodesTable['FrequencyMean'] = []
    episodesTable['Power'] = []
    episodesTable['PowerMean'] = []
    episodesTable['DurationS'] = []
    episodesTable['DurationC'] = []
    episodesTable['Trial'] = []
    episodesTable['Channel'] = []
    episodesTable['Onset'] = []
    episodesTable['Offset'] = []
    episodesTable['SNR'] = []
    episodesTable['SNRMean'] = []

    # %% Accounting for the frequency spread of the wavelet

    # Here, we compute the bandpass response as given by the wavelet
    # formula and apply half of the BP repsonse on top of the center frequency.
    # Because of log-scaling, the widths are not the same on both sides.

    detected = eBOSC_episode_sparsefreq(cfg_eBOSC, detected, TFR)

    # %%  Create continuous rhythmic episodes

    # define step size in adjacency matrix
    cfg_eBOSC['fstp'] = 1

    # add zeros
    padding = np.zeros([cfg_eBOSC['fstp'],detected.shape[1]])
    detected_remaining = np.vstack([padding, detected, padding])
    detected_remaining[:,0] = 0
    detected_remaining[:,-1] = 0
    # detected_remaining serves as a dummy matrix; unless all entries from detected_remaining are
    # removed, we will continue extracting episodes
    tmp_B1 = np.vstack([padding, TFR*detected, padding])
    tmp_B1[:,0] = 0
    tmp_B1[:,-1] = 0
    detected_new = np.zeros(detected.shape)

    while sum(sum(detected_remaining)) > 0:
        # sampling point counter
        x = []
        y = []
        # find seed (remember that numpy uses row-first format!)
        # we need increasing x-axis sorting here
        [tmp_y,tmp_x] = np.where(np.matrix.transpose(detected_remaining)==1)
        x.append(tmp_x[0])
        y.append(tmp_y[0])
        # check next sampling point
        chck = 0
        while chck == 0:
            # next sampling point
            next_point = y[-1]+1
            next_freqs = np.arange(x[-1]-cfg_eBOSC['fstp'],
                          x[-1]+cfg_eBOSC['fstp']+1)
            tmp = np.where(detected_remaining[next_freqs,next_point]==1)[0]
            if tmp.size > 0:
                y.append(next_point)
                if tmp.size > 1:
                    # JQK 161017: It is possible that an episode is branching
                    # two ways, hence we follow the 'strongest' branch;
                    # Note that there is no correction for 1/f here, but
                    # practically, it leads to satisfying results
                    # (i.e. following the longer episodes).
                    tmp_data = tmp_B1[next_freqs,next_point]
                    tmp = np.where(tmp_data == max(tmp_data))[0]
                x.append(next_freqs[tmp[0]])
            else:
                chck = 1

        # check for passing the duration requirement
        # get average frequency
        avg_frq = np.mean(cfg_eBOSC['F'][np.array(x)-cfg_eBOSC['fstp']])
        # match to closest frequency
        [tmp_a, indF] = find_nearest_value(cfg_eBOSC['F'], avg_frq)
        # check number of data points to fulfill number of cycles criterion
        num_pnt = np.floor((cfg_eBOSC['fsample']/ avg_frq) * int(np.reshape(cfg_eBOSC['threshold.duration'],[-1,1])[indF]))
        if len(y) >= num_pnt:
            # %% encode episode that crosses duration threshold
            episodesTable['RowID'].append(np.array(x)-cfg_eBOSC['fstp'])
            episodesTable['ColID'].append([np.single(y[0]), np.single(y[-1])])
            episodesTable['Frequency'].append(np.single(cfg_eBOSC['F'][episodesTable['RowID'][-1]]))
            episodesTable['FrequencyMean'].append(np.single(avg_frq))
            tmp_x = episodesTable['RowID'][-1]
            tmp_y = np.arange(int(episodesTable['ColID'][-1][0]),int(episodesTable['ColID'][-1][1])+1)
            linIdx = np.ravel_multi_index([np.reshape(tmp_x,[-1,1]),
                                  np.reshape(tmp_y,[-1,1])],
                                 dims=TFR.shape, order='C')
            episodesTable['Power'].append(np.single(TFR.flatten('C')[linIdx]))
            episodesTable['PowerMean'].append(np.mean(episodesTable['Power'][-1]))
            episodesTable['DurationS'].append(np.single(len(y)/cfg_eBOSC['fsample']))
            episodesTable['DurationC'].append(episodesTable['DurationS'][-1]*episodesTable['FrequencyMean'][-1])
            episodesTable['Trial'].append(cfg_eBOSC['tmp_trial']) # Note that the trial is non-zero-based
            episodesTable['Channel'].append(cfg_eBOSC['tmp_channel'])
            # episode onset in absolute time
            episodesTable['Onset'].append(cfg_eBOSC['time.time_tfr'][int(episodesTable['ColID'][-1][0])])
            # episode offset in absolute time
            episodesTable['Offset'].append(cfg_eBOSC['time.time_tfr'][int(episodesTable['ColID'][-1][-1])])
            # extract (static) background power at frequencies
            episodesTable['SNR'].append(episodesTable['Power'][-1]/
                                 eBOSC['static.pt'].iloc[cfg_eBOSC['tmp_channelID'],
                                                         episodesTable['RowID'][-1]].values)
            episodesTable['SNRMean'].append(np.mean(episodesTable['SNR'][-1]))

            # remove processed segment from detected matrix
            detected_remaining[x,y] = 0
            # set all detected points to one in binary detected matrix
            rows = episodesTable['RowID'][-1]
            cols = np.arange(int(episodesTable['ColID'][-1][0]),
                                  int(episodesTable['ColID'][-1][1])+1)
            detected_new[rows,cols] = 1
        else:
            # %% remove episode from consideration due to being lower than duration
            detected_remaining[x,y] = 0

        # some sanity checks that episode selection was sensible
        #plt.imshow(detected, extent=[0, 1, 0, 1])
        #plt.imshow(detected_new, extent=[0, 1, 0, 1])

    # %%  Exclude temporal amplitude "leakage" due to wavelet smearing
    # temporarily pass on power threshold for easier access
    cfg_eBOSC['tmp.pt'] = eBOSC['static.pt'].loc[cfg_eBOSC['tmp_channel']].values

    # SQ note: This doesn't work too well so fuck it
    # only do this if there are any episodes to fine-tune
    if cfg_eBOSC['postproc.use'] == 'yes' and len(episodesTable['Trial']) > 0:
        if cfg_eBOSC['postproc.method'] == 'FWHM':
            [episodesTable, detected_new] = eBOSC_episode_postproc_fwhm(cfg_eBOSC, episodesTable, TFR)
        elif cfg_eBOSC['postproc.method'] == 'MaxBias':
            [episodesTable, detected_new] = eBOSC_episode_postproc_maxbias(cfg_eBOSC, episodesTable, TFR)

    # %% remove episodes and part of episodes that fall into 'shoulder'

    if len(episodesTable['Trial']) > 0 and cfg_eBOSC['pad.detection_sample']>0:
        episodesTable = eBOSC_episode_rm_shoulder(cfg_eBOSC,detected_new,episodesTable)

    # %% if an episode list already exists, append results

    if 'episodes' in eBOSC:
        # initialize dictionary entries if not existing
        if not len(eBOSC['episodes']):
            for entry in episodesTable:
                eBOSC['episodes'][entry] = []
        # append current results
        for entry in episodesTable:
            episodesTable[entry] = eBOSC['episodes'][entry] + episodesTable[entry]

    return episodesTable, detected_new

def eBOSC_wrapper(cfg_eBOSC: dict, data: pd.DataFrame) -> Tuple[dict, dict]:
    """Main eBOSC wrapper function. Executes eBOSC subfunctions.

    Parameters
    ----------
    cfg_eBOSC : dict
        Configuration dictionary containing the following entries:
        - F: frequency sampling
        - wavenumber: wavelet family parameter (time-frequency tradeoff)
        - fsample: current sampling frequency of EEG data
        - pad.tfr_s: padding following wavelet transform to avoid edge artifacts in seconds (bi-lateral)
        - pad.detection_s: padding following rhythm detection in seconds (bi-lateral); 'shoulder' for BOSC eBOSC.detected matrix to account for duration threshold
        - pad.total_s: complete padding (WL + shoulder)
        - pad.background_s: padding of segments for BG (only avoiding edge artifacts)
        - threshold.excludePeak: lower and upper bound of frequencies to be excluded during background fit (Hz)
        - threshold.duration: vector of duration thresholds at each frequency
        - threshold.percentile: percentile of background fit for power threshold
        - postproc.use: Post-processing of rhythmic eBOSC.episodes, i.e., wavelet 'deconvolution' (default = 'no')
        - postproc.method: Deconvolution method (default = 'MaxBias', FWHM: 'FWHM')
        - postproc.edgeOnly: Deconvolution only at on- and offsets of eBOSC.episodes? (default = 'yes')
        - postproc.effSignal: Power deconvolution on whole signal or signal above power threshold? (default = 'PT')
        - channel: Subset of channels? (default: [] = all)
        - trial: Subset of trials? (default: [] = all)
        - trial_background: Subset of trials for background? (default: [] = all)
    data : pd.DataFrame
        Input time series data as a Pandas DataFrame with:
        - channels as columns
        - multiindex containing: 'time', 'epoch'

    Returns
    -------
    tuple
        Tuple containing (eBOSC, cfg).
        eBOSC is the main eBOSC output dictionary containing:
        - episodes: Dictionary of individual rhythmic episodes (see eBOSC_episode_create)
        - detected: DataFrame of binary detected time-frequency points (prior to episode creation)
        - detected_ep: DataFrame of binary detected time-frequency points (following episode creation)
        cfg is the config structure (see input)
    """

    # %% get list of channel names (very manual solution, replace if possible)

    channelNames = list(data.columns.values)
    channelNames.remove('time')
    channelNames.remove('condition')
    channelNames.remove('epoch')

    # %% define some defaults for included channels and trials, if not specified

    if not cfg_eBOSC['channel']:
        cfg_eBOSC['channel'] = channelNames # list of channel names

    if not cfg_eBOSC['trial']:
        # remember to count trial 1 as zero
        cfg_eBOSC['trial'] = list(np.arange(0,len(pd.unique(data['epoch']))))
    # else: # this ensures the zero count
    #     cfg_eBOSC['trial'] = list(np.array(cfg_eBOSC['trial']))

    if not cfg_eBOSC['trial_background']:
        cfg_eBOSC['trial_background'] = list(np.arange(0,len(pd.unique(data['epoch']))))
    # else: # this ensures the zero count
    #     cfg_eBOSC['trial_background'] = list(np.array(cfg_eBOSC['trial_background']) - 1)

    # %% calculate the sample points for paddding

    cfg_eBOSC['pad.tfr_sample'] = int(cfg_eBOSC['pad.tfr_s'] * cfg_eBOSC['fsample'])
    cfg_eBOSC['pad.detection_sample'] = int(cfg_eBOSC['pad.detection_s'] * cfg_eBOSC['fsample'])
    cfg_eBOSC['pad.total_s'] = cfg_eBOSC['pad.tfr_s'] + cfg_eBOSC['pad.detection_s']
    cfg_eBOSC['pad.total_sample'] = int(cfg_eBOSC['pad.tfr_sample'] + cfg_eBOSC['pad.detection_sample'])
    cfg_eBOSC['pad.background_sample'] = int(cfg_eBOSC['pad.tfr_sample'])

    # %% calculate time vectors (necessary for preallocating data frames)

    n_trial = len(cfg_eBOSC['trial'])
    n_freq = len(cfg_eBOSC['F'])
    n_time_total = len(pd.unique(data.loc[data['epoch']==0, ('time')]))
    # copy potentially non-continuous time values (assume that epoch is labeled 0)
    cfg_eBOSC['time.time_total'] = data.loc[data['epoch']==0, ('time')].values
    # alternatively: create a new time vector that is non-continuous and starts at zero
    # np.arange(0, 1/cfg_eBOSC['fsample']*(n_time_total) , 1/cfg_eBOSC['fsample'])
    # get timing and info for post-TFR padding removal
    tfr_time2extract = np.arange(cfg_eBOSC['pad.tfr_sample'], n_time_total-cfg_eBOSC['pad.tfr_sample'],1)
    cfg_eBOSC['time.time_tfr'] = cfg_eBOSC['time.time_total'][tfr_time2extract]
    n_time_tfr = len(cfg_eBOSC['time.time_tfr'])
    # get timing and info for post-detected padding removal
    det_time2extract = np.arange(cfg_eBOSC['pad.detection_sample'], n_time_tfr-cfg_eBOSC['pad.detection_sample'],1)
    cfg_eBOSC['time.time_det'] = cfg_eBOSC['time.time_tfr'][det_time2extract]

    # %% preallocate data frames

    eBOSC = {}
    eBOSC['static.bg_pow'] = pd.DataFrame(columns=cfg_eBOSC['F'])
    eBOSC['static.bg_log10_pow'] = pd.DataFrame(columns=cfg_eBOSC['F'])
    eBOSC['static.pv'] = pd.DataFrame(columns=['slope', 'intercept'])
    eBOSC['static.mp'] = pd.DataFrame(columns=cfg_eBOSC['F'])
    eBOSC['static.pt'] = pd.DataFrame(columns=cfg_eBOSC['F'])

    # Multiindex for channel x trial x frequency x time
    arrays = np.array([cfg_eBOSC['channel'],cfg_eBOSC['trial'],cfg_eBOSC['F'], cfg_eBOSC['time.time_det']],dtype=object)
    #tuples = list(zip(*arrays))
    names=["channel", "trial", "frequency", "time"]
    index=pd.MultiIndex.from_product(arrays,names=names)
    nullData=np.zeros(len(arrays[0]) * len(arrays[1]) * len(arrays[2]) * len(arrays[3]) )
    eBOSC['detected'] = pd.DataFrame(data=nullData, index=index)
    eBOSC['detected_ep'] = eBOSC['detected'].copy()
    del nullData, index

    eBOSC['episodes'] = {}

    # %% main eBOSC loop

    for channel in cfg_eBOSC['channel']:
        print('Channel: ' + channel + '; Nr. ' + str(cfg_eBOSC['channel'].index(channel)+1) + '/' + str(len(cfg_eBOSC['channel'])))
        cfg_eBOSC['tmp_channelID'] = cfg_eBOSC['channel'].index(channel)
        cfg_eBOSC['tmp_channel'] = channel

        # %% Step 1: time-frequency wavelet decomposition for whole signal to prepare background fit
        n_trial = len(cfg_eBOSC['trial'])
        n_freq = len(cfg_eBOSC['F'])
        n_time = len(pd.unique(data.loc[data['epoch']==0, ('time')]))
        TFR = np.zeros((n_trial, n_freq, n_time))
        TFR[:] = np.nan
        for trial in cfg_eBOSC['trial']:
            eegsignal = data.loc[data['epoch']==trial, (channel)]
            F = cfg_eBOSC['F']
            Fsample = cfg_eBOSC['fsample']
            wavenumber = cfg_eBOSC['wavenumber']
            [TFR[trial,:,:], tmp, tmp] = BOSC_tf(eegsignal,F,Fsample,wavenumber)
            del eegsignal,F,Fsample,wavenumber,tmp

        # %% plot example time-frequency spectrograms (only for intuition/debugging)
        # assumes that multiple trials are present
        # plt.imshow(TFR[0,:,:], extent=[0, 1, 0, 1])
        # plt.imshow(TFR[:,:,:].mean(axis=0), extent=[0, 1, 0, 1])
        # plt.imshow(TFR[:,:,:].mean(axis=1), extent=[0, 1, 0, 1])
        # plt.imshow(TFR[:,:,:].mean(axis=2), extent=[0, 1, 0, 1])

        # %% Step 2: robust background power fit (see 2020 NeuroImage paper)

        [eBOSC, pt, dt] = eBOSC_getThresholds(cfg_eBOSC, TFR, eBOSC)

        # %% application of thresholds to single trials

        for trial in cfg_eBOSC['trial']:
            # print('Trial Nr. ' + str(trial+1) + '/' + str(len(cfg_eBOSC['trial'])))
            # encode current trial ID for later
            cfg_eBOSC['tmp_trialID'] = trial
            # trial ID in the intuitive convention
            cfg_eBOSC['tmp_trial'] = cfg_eBOSC['trial'].index(trial)+1

            # get wavelet transform for single trial
            # tfr padding is removed to avoid edge artifacts from the wavelet
            # transform. Note that a padding fpr detection remains attached so that there
            # is no problems with too few sample points at the edges to
            # fulfill the duration criterion.
            time2extract = np.arange(cfg_eBOSC['pad.tfr_sample'], TFR.shape[2]-cfg_eBOSC['pad.tfr_sample'],1)
            TFR_ = np.transpose(TFR[trial,:,time2extract],[1,0])

            # %% Step 3: detect rhythms and calculate Pepisode
            # The next section applies both the power and the duration
            # threshold to detect individual rhythmic segments in the continuous signals.
            detected = np.zeros((TFR_.shape))
            for f in range(len(cfg_eBOSC['F'])):
                detected[f,:] = BOSC_detect(TFR_[f,:],pt[f],dt[f][0],cfg_eBOSC['fsample'])

            # remove padding for detection (matrix with padding required for refinement)
            time2encode = np.arange(cfg_eBOSC['pad.detection_sample'], detected.shape[1]-cfg_eBOSC['pad.detection_sample'],1)
            eBOSC['detected'].loc[(channel, trial)] = np.reshape(detected[:,time2encode],[-1,1])

            # %% Step 4 (optional): create table of separate rhythmic episodes
            [episodes, detected_ep] = eBOSC_episode_create(cfg_eBOSC,TFR_,detected,eBOSC)
            # insert detected episodes into episode structure
            eBOSC['episodes'] = episodes

            # remove padding for detection (already done for eBOSC.episodes)
            time2encode = np.arange(cfg_eBOSC['pad.detection_sample'], detected_ep.shape[1]-cfg_eBOSC['pad.detection_sample'],1)
            eBOSC['detected_ep'].loc[(channel, trial)] = np.reshape(detected_ep[:,time2encode],[-1,1])

            # %% Supplementary Plot: original eBOSC.detected vs. sparse episode power
            # import matplotlib.pyplot as plt
            # fig, axes = plt.subplots(nrows=2, ncols=1)
            # detected_cur = eBOSC['detected_ep'].loc[(channel, trial)]
            # detected_cur = detected_cur.pivot_table(index=['frequency'], columns='time')
            # curPlot = detected_cur*TFR_[:,time2encode]
            # axes[0].imshow(curPlot, aspect='auto', vmin = 0, vmax = 1)
            # detected_cur = eBOSC['detected'].loc[(channel, trial)]
            # detected_cur = detected_cur.pivot_table(index=['frequency'], columns='time')
            # curPlot = detected_cur*TFR_[:,time2encode]
            # axes[1].imshow(curPlot, aspect='auto', vmin = 0, vmax = 1)

    # %% return dictionaries back to caller script
    return eBOSC, cfg_eBOSC


def compute_eBOSC_parallel(chan_name: str, MNE_object: mne.Epochs, subj_id: str, elec_df: pd.DataFrame, event_name: str, ev_dict: dict, conditions: List[str],
                           do_plot: bool = False, save_path: str | None = None,
                           do_save: bool = False, mean_across_time: bool = False, mean_across_freqs: bool = False, both_dfs: bool = True, **kwargs) -> None:
    """Parallelize eBOSC computation over many channels simultaneously.

    This function is meant to parallelize our BOSC code to be computed over many channels simultaneously and save the results
    to individual dataframes.

    Parameters
    ----------
    chan_name : str
        Channel name.
    MNE_object : mne.Epochs
        MNE epochs object.
    subj_id : str
        Subject ID.
    elec_df : pd.DataFrame
        Electrode DataFrame.
    event_name : str
        Event name.
    ev_dict : dict
        Event dictionary.
    conditions : list
        List of conditions.
    do_plot : bool, optional
        Whether to plot. Default is False.
    save_path : str, optional
        Root directory for optional CSV outputs. Default is ``None``
        (required when ``do_save=True``). Cluster paths are no longer hard-coded.
    do_save : bool, optional
        Whether to save results. Default is False.
    mean_across_time : bool, optional
        Whether to average across time. Default is False.
    mean_across_freqs : bool, optional
        Whether to average across frequencies. Default is False.
    both_dfs : bool, optional
        Whether to create both dataframes. Default is True.
    **kwargs
        Additional keyword arguments for eBOSC configuration.

    Returns
    -------
    None
    """
    if do_save and not save_path:
        raise ValueError("save_path is required when do_save=True")
    if do_save:
        out_dir = f'{save_path}/{subj_id}/scratch/eBOSC/{event_name}/dfs'
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)

    data_df = MNE_object.copy().pick_channels([chan_name]).to_data_frame(time_format=None)

    # parameters for eBOSC
    cfg_eBOSC = kwargs
    cfg_eBOSC['channel'] = [chan_name]

    # Compute BOSC:
    [eBOSC, cfg] = eBOSC_wrapper(cfg_eBOSC, data_df)

    # Cut off buffer time
    if ev_dict[event_name][0] < 0:
        eBOSC['detected'] = eBOSC['detected'].query(f'(time>=0) & (time<={ev_dict[event_name][1]})')

    eBOSC['detected'] = eBOSC['detected'].reset_index().rename(columns={0:'prop_detect'})

    # Update: Let's actually do this AFTER loading the saved BOSC results so we are not being redundant.
    # # Add events to the BOSC data:
    # event_df['trial'] = eBOSC['detected']['trial'].unique()
    # eBOSC['detected'] = eBOSC['detected'].merge(event_df, on=['trial'])

    # identify frequency bands
    eBOSC['detected']['fband'] = eBOSC['detected'].frequency.apply(lambda x: 'theta' if x<10 else 'alpha' if (x>=10) & (x<14) else 'beta' if (x>=14) & (x<30) else 'slowgamma' if (x>=30) & (x<55) else 'hfa')

    # # get rid of all the annoying line messages
    # _clear_output(wait=True)

    # Dataframe for saving
    if both_dfs:
        time_averaged_df = pd.DataFrame(eBOSC['detected'].groupby(['trial', 'frequency']).mean()).reset_index().drop(columns=['time'])
        time_averaged_df.insert(0,'channel', chan_name)
        time_averaged_df.insert(0, 'region', elec_df[elec_df.label==chan_name].salman_region.values[0])
        time_averaged_df.insert(0,'subj', subj_id)
        time_averaged_df['event'] = event_name
        if do_save:
            time_averaged_df.to_csv(f'{save_path}/{subj_id}/scratch/eBOSC/{event_name}/dfs/{chan_name}_time_averaged_df.csv', index=False)

        time_resolved_df = eBOSC['detected'].groupby(['trial', 'fband', 'time']).mean().reset_index().drop(columns=['frequency'])
        if do_save:
            time_resolved_df.to_csv(f'{save_path}/{subj_id}/scratch/eBOSC/{event_name}/dfs/{chan_name}_time_resolved_df.csv', index=False)

    if mean_across_time:
        time_averaged_df = pd.DataFrame(eBOSC['detected'].groupby(['trial', 'frequency']).mean()).reset_index().drop(columns=['time'])
        time_averaged_df.insert(0,'channel', chan_name)
        time_averaged_df.insert(0, 'region', elec_df[elec_df.label==chan_name].salman_region.values[0])
        time_averaged_df.insert(0,'subj', subj_id)
        time_averaged_df['event'] = event_name
        if do_save:
            time_averaged_df.to_csv(f'{save_path}/{subj_id}/scratch/eBOSC/{event_name}/dfs/{chan_name}_time_averaged_df.csv', index=False)
    elif mean_across_freqs:
        # Average across frequencies within a band, rename some columns
        time_resolved_df = eBOSC['detected'].groupby(['trial', 'fband', 'time']).mean().reset_index().drop(columns=['frequency'])
        if do_save:
            time_resolved_df.to_csv(f'{save_path}/{subj_id}/scratch/eBOSC/{event_name}/dfs/{chan_name}_time_resolved_df.csv', index=False)

#     THE FOLLOWING CODE APPLIE TO TFR parallelized code as well!!
#     if do_plot:
#         # If we want to plot we need the event data and the condition information
#         fig, ax = plt.subplots(nrows=1, ncols=2, figsize=[10,5], sharex=True, sharey=True)
#         for ix, cond in enumerate(conditions):
#             # Plot:
#             detected_avg = pd.DataFrame(eBOSC['detected'].query(cond).groupby(['frequency', 'time']).mean().drop(columns=['trial'])['prop_detect'])

#             # eBOSC['detected'].groupby(level=['frequency', 'time']).mean()
#             detected_avg = detected_avg.pivot_table(index=['frequency'], columns='time')
#             cur_multiindex = eBOSC['detected'].index
#             cur_time = eBOSC['detected']z.time.unique()
#             # cur_multiindex.get_level_values('time').unique()
#             cur_freq = eBOSC['detected'].frequency.unique()
#             # cur_multiindex.get_level_values('frequency').unique()


