import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy as sp

from .config import WORKING_DTYPE
from .validation import ensure_dependency

# NumPy dtype object resolved once at import (config stores the name string only).
_WORKING_DTYPE = np.dtype(WORKING_DTYPE).type


def _yba_roi_excel_path() -> Path:
    """Return path to the packaged YBA ROI lookup table."""

    return Path(__file__).resolve().parent / "YBA_ROI_labelled.xlsx"


# There are some things that MNE is not that good at, or simply does not do. Let's write our own code for these.
@lru_cache(maxsize=1)
def _load_yba_roi_labels() -> pd.DataFrame:
    """Load and normalize the packaged YBA ROI lookup table once."""

    file_path = _yba_roi_excel_path()
    yba_roi_labels = pd.read_excel(file_path)
    yba_roi_labels['Long.name'] = (
        yba_roi_labels['Long.name'].astype(str).str.lower().str.replace(" ", "", regex=False)
    )
    return yba_roi_labels


def _normalize_roi_label(value):
    """Normalize electrode label text for atlas lookups."""

    if pd.isna(value):
        return np.nan
    return str(value).lower().replace(" ", "").strip()


def select_rois_picks(elec_data: pd.DataFrame, chan_name: str, manual_col: str = 'collapsed_manual'):
    """Map one channel to a collapsed ROI using lab atlas columns.

    Required / used columns (site-dependent): ``label``, ``NMM``, ``BN246``,
    ``YBA_1``, and optionally ``collapsed_manual``. Lab-specific alias rules —
    not a general atlas.

    Parameters
    ----------
    elec_data : pd.DataFrame
        Electrode data DataFrame.
    chan_name : str
        Channel name.
    manual_col : str, optional
        Manual column name. Default is 'collapsed_manual'.

    Returns
    -------
    str
        ROI label.
    """

    yba_roi_labels = _load_yba_roi_labels()

    chan_rows = elec_data.loc[elec_data.label == chan_name]
    if chan_rows.empty:
        raise KeyError(f"Channel {chan_name!r} was not found in electrode metadata.")

    chan_row = chan_rows.iloc[0]

    roi = np.nan
    nmm_label = _normalize_roi_label(chan_row.get('NMM'))
    bn246_label = _normalize_roi_label(chan_row.get('BN246'))

    # Account for individual differences in labelling:
    yba_label = _normalize_roi_label(chan_row.get('YBA_1'))
    manual_label = _normalize_roi_label(chan_row.get(manual_col))

    # Only NMM assigns entorhinal cortex. This takes precedence over
    # everything below, so guard the YBA/manual lookups with `pd.isna(roi)`
    # to avoid clobbering it.
    if isinstance(nmm_label, str) and 'entorhinal' in nmm_label:
        roi = 'EC'

    if pd.isna(roi):
        if pd.isna(manual_label):
            # First priority: use YBA labels if there is no manual label.
            try:
                roi = yba_roi_labels.loc[yba_roi_labels['Long.name'] == yba_label, 'Custom'].iat[0]
            except IndexError:
                # This is probably white matter or out of brain, but not manually labelled as such
                roi = np.nan
        else:
            # A manual label always takes precedence over the automated YBA
            # lookup (not just when YBA says "unknown").
            if 'thalamus' in manual_label:
                # prioritize thalamus labels! Which are not present in YBA for some reason
                roi = 'THAL'
            else:
                try:
                    roi = yba_roi_labels.loc[yba_roi_labels['Long.name'] == manual_label, 'Custom'].iat[0]
                except IndexError:
                    # This is probably white matter or out of brain, and manually labelled as such
                    roi = np.nan

    # Next  use BN246 labels if still unlabeled
    if pd.isna(roi):
        # Just use the dumb BN246 label from LeGui, stripping out the hemisphere which we don't care too much about at the moment
        if isinstance(bn246_label, str) and 'hipp' in bn246_label:
            roi = 'HPC'
        elif isinstance(bn246_label, str) and 'amyg' in bn246_label:
            roi = 'AMY'
        elif isinstance(bn246_label, str) and 'ins' in bn246_label:
            roi = 'INS'
        elif isinstance(bn246_label, str) and 'ifg' in bn246_label:
            roi = 'IFG'
        elif isinstance(bn246_label, str) and 'org' in bn246_label:
            roi = 'OFC'
        elif isinstance(bn246_label, str) and 'mfg' in bn246_label:
            roi = 'dlPFC'
        elif isinstance(bn246_label, str) and 'sfg' in bn246_label:
            roi = 'dmPFC'

    if pd.isna(roi):
        # Just use the dumb NMM label from LeGui, stripping out the hemisphere which we don't care too much about at the moment
        if isinstance(nmm_label, str) and 'hippocampus' in nmm_label:
            roi = 'HPC'
        if isinstance(nmm_label, str) and 'amygdala' in nmm_label:
            roi = 'AMY'
        if isinstance(nmm_label, str) and 'acgc' in nmm_label:
            roi = 'ACC'
        if isinstance(nmm_label, str) and 'mcgc' in nmm_label:
            roi = 'MCC'
        if isinstance(nmm_label, str) and 'ofc' in nmm_label:
            roi = 'OFC'
        if isinstance(nmm_label, str) and 'mfg' in nmm_label:
            roi = 'dlPFC'
        if isinstance(nmm_label, str) and 'sfg' in nmm_label:
            roi = 'dmPFC'

    if pd.isna(roi):
        # This is mostly temporal gyrus
        roi = 'Unknown'

    return roi

def select_picks_rois(elec_data: pd.DataFrame, roi=None):
    """Select electrodes for specific ROI.

    Parameters
    ----------
    elec_data : pd.DataFrame
        Electrode data DataFrame.
    roi : str or list, optional
        ROI name or list of ROI names.

    Returns
    -------
    list
        List of electrode labels.
    """

    # Site specific processing:
    if roi == 'anterior_cingulate':
        # here is my approximation of anterior cingulate in the YBA atlas
        # TODO improve this
        roi = ['cingulate gyrus a', 'cingulate gyrus b', 'cingulate gyrus c']

    if roi == 'entorhinal':
        # entorhinal is not in the YBA atlas
        picks = elec_data[elec_data.NMM.str.lower().str.contains(roi)].label.tolist()
        return picks

    if isinstance(roi, str):
        picks = elec_data[elec_data.YBA_1.str.lower().str.contains(roi)].label.tolist()
    elif isinstance(roi, list):
        # then assume the user wants to group several regions. Copy first so
        # we don't mutate the caller's list via `.remove()`/`+=` below.
        roi = list(roi)
        picks_ec = None
        if 'anterior_cingulate' in roi:
            roi.remove('anterior_cingulate')
            roi += ['cingulate gyrus a', 'cingulate gyrus b', 'cingulate gyrus c']
        elif 'entorhinal' in roi:
            roi.remove('entorhinal')
            picks_ec =  elec_data[elec_data.NMM.str.lower().str.contains('entorhinal')].label.tolist()
        picks = elec_data[elec_data.YBA_1.str.lower().str.contains('|'.join(roi))].label.tolist()
        if picks_ec is not None:
            picks += picks_ec

    else:
        # Just grab everything
        picks = elec_data.label.tolist()

    return picks

def lfp_sta(ev_times: np.ndarray, signal: np.ndarray, sr: float, pre: float, post: float):
    """Compute spike-triggered average for LFP signal.

    Parameters
    ----------
    ev_times : np.ndarray
        Event times in seconds.
    signal : np.ndarray
        Signal for averaging.
    sr : float
        Sampling rate.
    pre : float
        Pre-event window in seconds.
    post : float
        Post-event window in seconds.

    Returns
    -------
    tuple
        Tuple containing (sta, ste).
    """

    num_evs = len(ev_times)
    ev_in_samples = (ev_times * sr).astype(int)
    pre_in_samples = int(pre  * sr)
    post_in_samples = int(post * sr)
    window_len = pre_in_samples + post_in_samples

    # Use NaN (not zero) as the "unfilled" sentinel so that rows skipped for
    # being too close to a signal boundary are properly excluded by
    # np.nanmean/np.nanstd below, instead of being averaged in as spurious 0s.
    lfp_pre_avg = np.full([num_evs, window_len], np.nan)
    for sidx in range(0, num_evs):
        idx1 = math.ceil(ev_in_samples[sidx]) - pre_in_samples
        idx2 = math.floor(ev_in_samples[sidx]) + post_in_samples
        if len(range(idx1, idx2)) != window_len:
            continue
        # Negative idx1/overflowing idx2 would otherwise silently wrap around
        # (negative indexing) or shrink the slice instead of raising, so skip
        # events whose window falls outside the signal explicitly.
        if idx1 < 0 or idx2 > len(signal):
            continue
        try:
            lfp_pre_avg[sidx, :] = signal[idx1:idx2]  # - nanmean(raw_lfp(idx1:idx2)); % subtract the mean of the signal
        except ValueError:
            continue

    sta = np.nanmean(lfp_pre_avg, axis=0)
    # SEM denominator must be the number of *trials* contributing to each
    # timepoint (not the number of timepoints, i.e. not len(sta)).
    n_valid = np.maximum(np.sum(~np.isnan(lfp_pre_avg), axis=0), 1)
    ste = np.nanstd(lfp_pre_avg, axis=0) / np.sqrt(n_valid)
    return sta, ste


def plot_TFR(data: np.ndarray, freqs: np.ndarray, pre_win: float, post_win: float, sr: float, title: str):
    """Plot time-frequency representation.

    Parameters
    ----------
    data : np.ndarray
        TFR data array.
    freqs : np.ndarray
        Frequency array.
    pre_win : float
        Pre-window in seconds.
    post_win : float
        Post-window in seconds.
    sr : float
        Sampling rate.
    title : str
        Plot title.

    Returns
    -------
    matplotlib.figure.Figure
        Figure object.
    """
    import matplotlib.pyplot as plt

    f, tfr = plt.subplots(1, 1, figsize=[7, 4], dpi=300)

    tfr.imshow(data, aspect='auto', interpolation='bicubic', cmap='RdBu_r', vmin=-3, vmax=3)
    tfr.invert_yaxis()

    tfr.set_yticks(np.arange(0, len(freqs), 4))
    tfr.set_yticklabels(np.round(freqs[np.arange(0, len(freqs), 4)]), fontsize=10)
    tfr.set_xticks(np.linspace(0, data.shape[-1], data.shape[-1]//250))
    tfr.set_xticklabels(np.linspace(-(pre_win*1000), post_win*1000, data.shape[-1]//250))
    tfr.set_xlabel('Time (ms)', fontsize=12)
    tfr.set_ylabel('Frequency (Hz)', fontsize=12)
    tfr.vlines((pre_win * sr), 0, len(freqs)-1, 'k')

    f.suptitle(f'{title}')
    f.tight_layout()

    return f



def FOOOF_compute_epochs(epochs, tmin: float = 0, tmax: float = 1.5, **kwargs):
    """Compute FOOOF on epoched data.

    Prefer ``workflow.compute_spectral_features`` / ``build_spectral_pipeline_config``
    for beginner workflows. Requires the ``fooof`` extra
    (``pip install -e '.[analysis]'``).

    Parameters
    ----------
    epochs
        MNE Epochs object.
    tmin : float, optional
        Start time in seconds. Default is 0.
    tmax : float, optional
        End time in seconds. Default is 1.5.
    **kwargs
        Required FOOOFGroup keys: ``peak_width_limits``, ``min_peak_height``,
        ``peak_threshold``, ``max_n_peaks``, ``freq_range``.

    Returns
    -------
    tuple
        Tuple containing (FOOOFGroup_res, pd.DataFrame).
    """
    fooof = ensure_dependency("fooof", install_hint="pip install -e '.[analysis]'")
    from fooof import FOOOFGroup

    epo_spectrum = epochs.compute_psd(method='multitaper',
                                                tmin=tmin,
                                                tmax=tmax,
                                                verbose=False)

    psds = np.asarray(epo_spectrum._data, dtype=_WORKING_DTYPE)
    freqs = epo_spectrum.freqs

    # average across epochs
    psd_trial_avg = np.nanmean(psds, axis=0)

    required = (
        'peak_width_limits',
        'min_peak_height',
        'peak_threshold',
        'max_n_peaks',
        'freq_range',
    )
    missing = [k for k in required if k not in kwargs]
    if missing:
        raise ValueError(f"FOOOF_compute_epochs missing required kwargs: {missing}")

    # Initialize a FOOOFGroup object, with desired settings
    FOOOFGroup_res = FOOOFGroup(peak_width_limits=kwargs['peak_width_limits'],
                    min_peak_height=kwargs['min_peak_height'],
                    peak_threshold=kwargs['peak_threshold'],
                    max_n_peaks=kwargs['max_n_peaks'],
                    verbose=False)

    # Fit the FOOOF object
    FOOOFGroup_res.fit(freqs, psd_trial_avg, kwargs['freq_range'])

    all_chan_dfs = []
    # Go through individual channels; build DataFrames from arrays (avoid .tolist() copies).
    for chan in range(len(epochs.ch_names)):

        ind_fits = FOOOFGroup_res.get_fooof(ind=chan, regenerate=True)
        ind_fits.fit()
        # FOOOF trims to freq_range; peak markers must match that length (not full PSD).
        n_freqs = len(ind_fits.freqs)

        # Create a dataframe to store results
        chan_data_df = pd.DataFrame({
            'channel': epochs.ch_names[chan],
            'frequency': ind_fits.freqs,
            'PSD_raw': ind_fits.power_spectrum,
            'PSD_corrected': ind_fits._spectrum_flat,
            'in_FOOOF_peak': np.zeros(n_freqs, dtype=_WORKING_DTYPE),
            'peak_freq': np.zeros(n_freqs, dtype=_WORKING_DTYPE),
            'peak_height': np.zeros(n_freqs, dtype=_WORKING_DTYPE),
            'PSD_exp': ind_fits.get_params('aperiodic_params', 'exponent'),
        })

        # Get peak info
        peaks = fooof.analysis.get_band_peak_fm(ind_fits, band=(1, 30), select_highest=False)
        in_FOOOF_peaks = np.zeros(n_freqs, dtype=_WORKING_DTYPE)
        peak_freqs = np.zeros(n_freqs, dtype=_WORKING_DTYPE)
        peak_heights = np.zeros(n_freqs, dtype=_WORKING_DTYPE)

        # Iterate through the peaks and create dataframe friendly data that assigns each frequency to a peak (or not)
        if peaks is not None and np.ndim(peaks) == 1: # only one peak

            center_pk = peaks[0]
            low_freq = peaks[0] - (peaks[2]/2)
            high_freq = peaks[0] + (peaks[2]/2)
            pk_height = peaks[1]
            mask = (ind_fits.freqs >= low_freq) & (ind_fits.freqs <= high_freq)
            in_FOOOF_peaks[mask] = 1
            peak_freqs[mask] = center_pk
            peak_heights[mask] = pk_height

        elif peaks is not None and np.ndim(peaks) > 1: # more than one peak
            for ix, pk in enumerate(peaks):
                center_pk = pk[0]
                low_freq = pk[0] - (pk[2]/2)
                high_freq = pk[0] + (pk[2]/2)
                pk_height = pk[1]
                mask = (ind_fits.freqs >= low_freq) & (ind_fits.freqs <= high_freq)
                in_FOOOF_peaks[mask] = ix + 1
                peak_freqs[mask] = center_pk
                peak_heights[mask] = pk_height

        chan_data_df['in_FOOOF_peak'] = in_FOOOF_peaks
        chan_data_df['peak_freq'] = peak_freqs
        chan_data_df['peak_height'] = peak_heights

        all_chan_dfs.append(chan_data_df)


    return FOOOFGroup_res, pd.concat(all_chan_dfs)



# We put all of our basic FOOOF usage into a slightly clunky function that is meant to be used for running the regression
# over multiple channels in parallel using joblib/Dask/multiprocessing.Pool:
def compute_FOOOF_parallel(chan_name: str, MNE_object, subj_id: str, elec_df: pd.DataFrame, event_name: str, ev_dict: dict, band_dict: dict, conditions: list, do_plot: bool = False, save_path: str | None = None, do_save: bool = False, **kwargs):
    """Compute FOOOF for single channel in parallel.

    Parameters
    ----------
    chan_name : str
        Channel name.
    MNE_object
        MNE Epochs object.
    subj_id : str
        Subject ID.
    elec_df : pd.DataFrame
        Electrode DataFrame.
    event_name : str
        Event name.
    ev_dict : dict
        Event time dictionary.
    band_dict : dict
        Frequency band dictionary.
    conditions : list
        List of conditions.
    do_plot : bool, optional
        Whether to plot. Default is False.
    save_path : str, optional
        Root directory for optional CSV/plot outputs. Default is ``None``
        (required when ``do_save=True``). Cluster paths are no longer hard-coded.
    do_save : bool, optional
        Whether to save. Default is False.
    **kwargs
        Additional FOOOF arguments.

    Returns
    -------
    pd.DataFrame or None
        Results DataFrame if not saving.
    """
    if do_save and not save_path:
        raise ValueError("save_path is required when do_save=True")

    dfs = []
    # Can pick the epoch depending on the event being selected
    chan_epochs = MNE_object.copy().pick([chan_name])

    # FOOOF across all trials:
    FOOOFGroup_res, df_all = FOOOF_compute_epochs(chan_epochs, tmin=ev_dict[event_name][0], tmax=ev_dict[event_name][1],
                                                        band_dict=band_dict, **kwargs)

    df_all['PSD_raw'] =  sp.stats.zscore(df_all['PSD_raw'])
    # df_all['PSD_corrected'] =  sp.stats.zscore(df_all['PSD_corrected'])
    df_all['cond'] = 'all'
    df_all['event'] = event_name
    df_all['region'] = elec_df[elec_df.label==chan_name].salman_region.values[0]

    dfs.append(df_all)

    # Second, compute FOOOF only for the trials belonging to each condition of interest
    df_conds = []
    for cond in conditions:

        chan_epochs = MNE_object[cond].copy().pick([chan_name])

        FOOOFGroup_res, df_temp = FOOOF_compute_epochs(chan_epochs, tmin=ev_dict[event_name][0], tmax=ev_dict[event_name][1],
                                                        band_dict=band_dict, **kwargs)

        df_temp['cond'] = cond
        df_temp['event'] = event_name

        df_temp['region'] = elec_df[elec_df.label==chan_name].salman_region.values[0]

        df_conds.append(df_temp)

    df_conds = pd.concat(df_conds)
    df_conds['PSD_raw'] =  sp.stats.zscore(df_conds['PSD_raw'])
    # df_conds['PSD_corrected'] =  sp.stats.zscore(df_conds['PSD_corrected'])
    dfs.append(df_conds)

    chan_df = pd.concat(dfs)
    chan_df.insert(0,'participant', subj_id)

    if do_plot:
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig = sns.lineplot(data=chan_df, x='frequency', y='PSD_corrected', hue='cond')
        figure = fig.get_figure()
        figure.savefig(f'{save_path}/{subj_id}/scratch/FOOOF/{event_name}/plots/{chan_name}_FOOOF.pdf', dpi=100)
        plt.close()

    if do_save:
        # save this chan_df out
        chan_df.to_csv(f'{save_path}/{subj_id}/scratch/FOOOF/{event_name}/dfs/{chan_name}_df.csv', index=False)
    else:
        return chan_df



