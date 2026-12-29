"""Structural Observability reference implementation."""

from .affinity import (
    blend_affinities,
    construct_neighborhoods,
    construct_telemetry_affinity,
    construct_topology_affinity,
    normalize_affinity,
)
from .calibration import calibration_from_metrics, compute_calibration
from .claims import ClaimRung, ControlReport, classify_claims
from .independent_provenance import (
    load_pilot_inputs,
    paired_frame_independent_provenance_pilot,
    write_paired_frame_independent_provenance_pilot,
)
from .operators import (
    backward_diffusion_operator,
    harmonic_mutual_observability,
    normalize_directional_scores,
    observability_distance,
    rank_nodes,
    row_stochastic,
    simple_lagged_flow_operator,
)
from .paired_generalization import (
    paired_frame_generalization_suite,
    write_paired_frame_generalization_suite,
)
from .records import (
    CalibrationRecord,
    FrameRecord,
    MeshRecord,
    MOFRecord,
    RankingRecord,
    ShadowRecord,
    SOAConfig,
)
from .reporting import (
    grouped_summaries,
    suite_report,
    trials_to_csv,
    trials_to_jsonl,
    write_suite_exports,
)
from .shadow import SUPPORT_RULE, compare_observer_frames
from .soa import SOAResult, run_soa
from .suite import SuiteResult, TrialSummary, run_suite, summarize_trials
from .synthetic import (
    GraphConfig,
    IncidentConfig,
    ScenarioConfig,
    TelemetryConfig,
    generate_synthetic_mesh,
)

__all__ = [
    "SUPPORT_RULE",
    "CalibrationRecord",
    "ClaimRung",
    "ControlReport",
    "FrameRecord",
    "GraphConfig",
    "IncidentConfig",
    "MOFRecord",
    "MeshRecord",
    "RankingRecord",
    "SOAConfig",
    "SOAResult",
    "ScenarioConfig",
    "ShadowRecord",
    "SuiteResult",
    "TelemetryConfig",
    "TrialSummary",
    "backward_diffusion_operator",
    "blend_affinities",
    "calibration_from_metrics",
    "classify_claims",
    "compare_observer_frames",
    "compute_calibration",
    "construct_neighborhoods",
    "construct_telemetry_affinity",
    "construct_topology_affinity",
    "generate_synthetic_mesh",
    "grouped_summaries",
    "harmonic_mutual_observability",
    "load_pilot_inputs",
    "normalize_affinity",
    "normalize_directional_scores",
    "observability_distance",
    "paired_frame_generalization_suite",
    "paired_frame_independent_provenance_pilot",
    "rank_nodes",
    "row_stochastic",
    "run_soa",
    "run_suite",
    "simple_lagged_flow_operator",
    "suite_report",
    "summarize_trials",
    "trials_to_csv",
    "trials_to_jsonl",
    "write_paired_frame_generalization_suite",
    "write_paired_frame_independent_provenance_pilot",
    "write_suite_exports",
]
