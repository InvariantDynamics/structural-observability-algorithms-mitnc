from __future__ import annotations

from typing import Any

import numpy as np

from ..mesh import summarize_time_series as _legacy_summarize_time_series


def _validate_window(window: tuple[int, int], n_steps: int, name: str) -> tuple[int, int]:
    start, end = int(window[0]), int(window[1])
    if start < 0 or end <= start or end > n_steps:
        raise ValueError(
            f"{name} ({start}, {end}) must satisfy 0 <= start < end <= {n_steps}"
        )
    return start, end


def extract_windows_from_metadata(
    metadata: dict[str, Any],
    n_steps: int,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    raw_base = metadata.get("baseline_window")
    raw_inc = metadata.get("incident_window")
    baseline = None
    incident = None
    if raw_base is not None:
        if len(raw_base) != 2:
            raise ValueError("metadata.baseline_window must have length 2")
        baseline = _validate_window((int(raw_base[0]), int(raw_base[1])), n_steps, "baseline_window")
    if raw_inc is not None:
        if len(raw_inc) != 2:
            raise ValueError("metadata.incident_window must have length 2")
        incident = _validate_window((int(raw_inc[0]), int(raw_inc[1])), n_steps, "incident_window")
    return baseline, incident


def _safe_nanmean_axis1(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    safe = np.where(finite, values, 0.0)
    sums = safe.sum(axis=1)
    return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def _safe_nanmax_axis1(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    has_any = finite.any(axis=1)
    safe = np.where(finite, values, -np.inf)
    maxima = np.max(safe, axis=1)
    return np.where(has_any, maxima, 0.0)


def _safe_nanstd_axis1(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    means = _safe_nanmean_axis1(values)
    diff = np.where(finite, values - means[:, None, :], 0.0)
    var = np.where(counts > 0, (diff * diff).sum(axis=1) / np.maximum(counts, 1), 0.0)
    return np.sqrt(np.maximum(var, 0.0))


def node_telemetry_observability(
    time_series: np.ndarray,
    *,
    baseline_window: tuple[int, int] | None = None,
    incident_window: tuple[int, int] | None = None,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Return data-driven per-node telemetry observability weights in ``[0, 1]``.

    A node receives weight ``0.0`` if it has no finite telemetry samples in either
    requested window (when windows are supplied) or across the full series, or if
    its finite telemetry is completely flatlined at zero (``std <= epsilon`` and
    ``max(|x|) <= epsilon``). Otherwise it receives the finite coverage fraction
    in ``(0, 1]``.
    """
    values = np.asarray(time_series, dtype=float)
    if values.ndim != 3:
        raise ValueError("time_series must have shape nodes x time x features")
    n_nodes, n_steps, _ = values.shape
    mask = np.zeros(n_nodes, dtype=float)
    if n_nodes == 0:
        return mask

    if baseline_window is not None:
        b0, b1 = _validate_window(baseline_window, n_steps, "baseline_window")
        base_slice = values[:, b0:b1, :]
    else:
        base_slice = None
    if incident_window is not None:
        t0, t1 = _validate_window(incident_window, n_steps, "incident_window")
        inc_slice = values[:, t0:t1, :]
    else:
        inc_slice = None

    for i in range(n_nodes):
        node_vals = values[i]
        finite_all = node_vals[np.isfinite(node_vals)]
        if finite_all.size == 0:
            mask[i] = 0.0
            continue
        if base_slice is not None and not np.isfinite(base_slice[i]).any():
            mask[i] = 0.0
            continue
        if inc_slice is not None and not np.isfinite(inc_slice[i]).any():
            mask[i] = 0.0
            continue
        if float(np.std(finite_all)) <= epsilon and float(np.max(np.abs(finite_all))) <= epsilon:
            mask[i] = 0.0
            continue
        if inc_slice is not None:
            inc_finite = int(np.isfinite(inc_slice[i]).sum())
            mask[i] = float(inc_finite / max(1, inc_slice[i].size))
        else:
            mask[i] = float(finite_all.size / max(1, node_vals.size))
    return mask


def _node_features(window_values: np.ndarray) -> np.ndarray:
    n_nodes, n_steps, n_features = window_values.shape
    means = _safe_nanmean_axis1(window_values)
    maxima = _safe_nanmax_axis1(window_values)
    slopes = np.zeros((n_nodes, n_features), dtype=float)
    t = np.arange(n_steps, dtype=float)
    for i in range(n_nodes):
        for j in range(n_features):
            y = window_values[i, :, j]
            mask = np.isfinite(y)
            if mask.sum() < 3:
                continue
            design = np.vstack([t[mask], np.ones(mask.sum(), dtype=float)]).T
            slopes[i, j] = float(np.linalg.lstsq(design, y[mask], rcond=None)[0][0])
    features = np.concatenate([means, maxima, slopes], axis=1)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def summarize_time_series(
    time_series: np.ndarray,
    *,
    potential_mode: str = "baseline_shift",
    baseline_window: tuple[int, int] | None = None,
    incident_window: tuple[int, int] | None = None,
    epsilon: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic node features and positive anomaly potential.

    Supported ``potential_mode`` values:
    - ``"baseline_shift"`` (canonical v1): per-channel baseline-referenced shift
      ``|mean(X[:, t0:t1]) - mean(X[:, b0:b1])| / (std(X[:, b0:b1]) + epsilon)``
      averaged across channels, then z-scored and positive-clipped across nodes.
      Preserves constant boxcar-step anomalies on the root node and collapses
      under full-series time permutation.
    - ``"legacy_max_minus_mean"``: delegates to the frozen M0 v0.x potential.
    """
    values = np.asarray(time_series, dtype=float)
    if values.ndim != 3:
        raise ValueError("time_series must have shape nodes x time x features")
    n_nodes, n_steps, _ = values.shape

    if potential_mode == "legacy_max_minus_mean":
        if incident_window is not None:
            t0, t1 = _validate_window(incident_window, n_steps, "incident_window")
            return _legacy_summarize_time_series(values[:, t0:t1, :])
        return _legacy_summarize_time_series(values)

    if potential_mode != "baseline_shift":
        raise ValueError(f"unsupported potential_mode: {potential_mode!r}")

    if baseline_window is None or incident_window is None:
        raise ValueError(
            "baseline_window and incident_window are required for potential_mode='baseline_shift'"
        )
    b0, b1 = _validate_window(baseline_window, n_steps, "baseline_window")
    t0, t1 = _validate_window(incident_window, n_steps, "incident_window")

    base_slice = values[:, b0:b1, :]
    inc_slice = values[:, t0:t1, :]
    features = _node_features(inc_slice)

    base_mean = _safe_nanmean_axis1(base_slice)
    base_std = _safe_nanstd_axis1(base_slice)
    inc_mean = _safe_nanmean_axis1(inc_slice)
    valid_channel = np.isfinite(base_slice).any(axis=1) & np.isfinite(inc_slice).any(axis=1)
    per_channel = np.where(
        valid_channel,
        np.abs(inc_mean - base_mean) / (base_std + float(epsilon)),
        0.0,
    )
    channel_counts = valid_channel.sum(axis=1)
    raw_potential = np.where(
        channel_counts > 0,
        per_channel.sum(axis=1) / np.maximum(channel_counts, 1),
        0.0,
    )

    raw_potential = np.nan_to_num(raw_potential, nan=0.0, posinf=0.0, neginf=0.0)
    if n_nodes == 0:
        return features, raw_potential
    centered = raw_potential - float(raw_potential.mean())
    scale = float(raw_potential.std())
    if scale <= 1e-12:
        potential = np.zeros_like(raw_potential)
    else:
        potential = np.clip(centered / scale, 0.0, None)
    return features, potential
