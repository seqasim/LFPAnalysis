"""Validation helpers used by the stable workflow layer."""

from __future__ import annotations

from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from .exceptions import ConfigurationError, DataContractError, MissingDependencyError

PATHLIKE_TYPES = (str, Path)


def ensure_supported(value: str, *, field_name: str, supported: Sequence[str]) -> str:
    """Validate that a string config value belongs to a supported set."""
    if value not in supported:
        supported_text = ", ".join(sorted(supported))
        raise ConfigurationError(
            f"Unsupported {field_name} '{value}'. Supported values: {supported_text}."
        )
    return value


def ensure_dependency(module_name: str, *, install_hint: str | None = None):
    """Import a dependency or raise a workflow-specific error."""
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        hint = f" Install with `{install_hint}`." if install_hint else ""
        raise MissingDependencyError(
            f"The '{module_name}' dependency is required for this operation.{hint}"
        ) from exc


def resolve_existing_path(path_value: str | Path, *, field_name: str) -> Path:
    """Resolve a path-like value and ensure it exists."""
    if not isinstance(path_value, PATHLIKE_TYPES):
        raise ConfigurationError(f"{field_name} must be a filesystem path.")
    path = Path(path_value).expanduser().resolve()
    if not path.exists():
        raise ConfigurationError(f"{field_name} does not exist: {path}")
    return path


def normalize_name_list(values: Iterable[str] | None) -> list[str]:
    """Normalize optional channel-name lists."""
    if not values:
        return []
    return [str(value).strip() for value in values if str(value).strip()]


def validate_required_columns(
    dataframe: pd.DataFrame,
    *,
    required_columns: Sequence[str],
    schema_name: str,
) -> pd.DataFrame:
    """Validate that a dataframe satisfies a required column contract."""
    missing = [column for column in required_columns if column not in dataframe.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise DataContractError(f"{schema_name} is missing required columns: {missing_text}.")
    return dataframe


def assert_epochs_match_event_count(
    epochs,
    *,
    n_requested: int,
    event_name: str,
    data,
    tmin: float,
    tmax: float,
    transformed_event_times: list[float],
) -> None:
    """Raise if MNE dropped events so epoch count != non-NaN behavioral trials."""
    n_kept = len(epochs)
    if n_kept == n_requested:
        return

    drop_log = getattr(epochs, "drop_log", ())
    reason_counts = Counter(
        ",".join(str(item) for item in entry) if entry else "kept" for entry in drop_log
    )
    reason_counts.pop("kept", None)
    reason_text = ", ".join(f"{reason}: {count}" for reason, count in reason_counts.most_common())
    if not reason_text:
        reason_text = "unknown (no drop_log reasons)"

    rec_start = float(getattr(data, "times", [0.0])[0]) if hasattr(data, "times") else 0.0
    rec_end = float(data.times[-1]) if hasattr(data, "times") and len(data.times) else float("nan")
    oob_examples: list[str] = []
    for ix, event_time in enumerate(transformed_event_times):
        window_start = float(event_time) + float(tmin)
        window_end = float(event_time) + float(tmax)
        if window_start < rec_start or window_end > rec_end:
            oob_examples.append(
                f"trial {ix}: t={float(event_time):.3f}s window=[{window_start:.3f}, {window_end:.3f}]"
            )
        if len(oob_examples) >= 10:
            break

    message = (
        f"Epoch count mismatch for event '{event_name}': "
        f"requested {n_requested} non-NaN behavioral trials but kept {n_kept} "
        f"(dropped {n_requested - n_kept}). Drop reasons: {reason_text}. "
        f"Recording spans [{rec_start:.3f}, {rec_end:.3f}] s; "
        f"epoch window relative to each event is [{tmin}, {tmax}] s."
    )
    if oob_examples:
        message += (
            " Likely out-of-bounds after sync (check slope/offset): "
            + "; ".join(oob_examples)
        )
    else:
        message += (
            " If times look in-bounds, verify slope/offset were applied and "
            "that the neural recording covers the full task."
        )
    raise DataContractError(message)
