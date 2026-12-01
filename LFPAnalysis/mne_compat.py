"""Helpers for preloading and reading arrays from MNE Raw/Epochs objects.

Continuous ``Raw`` and epoched ``Epochs`` objects stay in ``WORKING_DTYPE``
(float64) for native MNE filtering and ``Epochs.save()`` compatibility.
Single-trial TFRs are stored in ``TFR_DTYPE`` (float32) to halve memory and
HDF5 disk footprint once MNE filtering is finished.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import WORKING_DTYPE

_WORKING_DTYPE = np.dtype(WORKING_DTYPE).type


def ensure_preloaded(data: Any):
    """Load data into memory when an in-RAM array is required."""
    if hasattr(data, "preload") and not data.preload and hasattr(data, "load_data"):
        data.load_data()
    return data


def get_mne_data_array(data: Any, *, copy: bool = False, dtype=None):
    """Return signal data as a NumPy array, compatible with Raw and Epochs.

    Prefer the preloaded ``_data`` buffer when available to avoid an extra
    materialization. MNE ``Raw.get_data`` does not accept ``copy``; ``Epochs``
    does.
    """
    if dtype is None:
        dtype = _WORKING_DTYPE
    ensure_preloaded(data)
    if hasattr(data, "_data") and data._data is not None and getattr(data, "preload", True):
        arr = data._data
        if copy:
            arr = np.array(arr, copy=True)
    else:
        try:
            arr = data.get_data(copy=copy)
        except TypeError:
            arr = data.get_data()
            if copy:
                arr = np.array(arr, copy=True)
    return np.asarray(arr, dtype=dtype)
