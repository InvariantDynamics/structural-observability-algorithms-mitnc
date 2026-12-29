"""Canonical SOA v1.0 repaired algorithms (additive namespace preserving M0 v0.x compatibility)."""

from .claims import classify_claims
from .mesh import (
    extract_windows_from_metadata,
    node_telemetry_observability,
    summarize_time_series,
)
from .operators import (
    backward_diffusion_operator,
    blend_affinities_observation_aware,
    neumann_backward_diffusion_operator,
    shadow_aware_backward_diffusion_operator,
)
from .reporting import (
    grouped_summaries,
    median_r_obs,
    ratio_of_means_r_obs,
    suite_report,
)
from .shadow import compare_observer_frames_v1
from .soa import SOAConfigV1, compute_calibration_v1, run_soa
from .support_credit import (
    build_observer_support_credit_controls,
    build_observer_support_credit_report,
)
from .suite import run_partial_observability_suite, run_suite, run_trial, summarize_trials
from .synthetic import (
    censor_mesh,
    generate_synthetic_mesh,
    shift_incident_window,
    simulate_telemetry,
)

__all__ = [
    "SOAConfigV1",
    "backward_diffusion_operator",
    "blend_affinities_observation_aware",
    "build_observer_support_credit_controls",
    "build_observer_support_credit_report",
    "censor_mesh",
    "classify_claims",
    "compare_observer_frames_v1",
    "compute_calibration_v1",
    "extract_windows_from_metadata",
    "generate_synthetic_mesh",
    "grouped_summaries",
    "median_r_obs",
    "neumann_backward_diffusion_operator",
    "node_telemetry_observability",
    "ratio_of_means_r_obs",
    "run_partial_observability_suite",
    "run_soa",
    "run_suite",
    "run_trial",
    "shadow_aware_backward_diffusion_operator",
    "shift_incident_window",
    "simulate_telemetry",
    "suite_report",
    "summarize_time_series",
    "summarize_trials",
]
