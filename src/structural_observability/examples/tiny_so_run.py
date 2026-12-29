from __future__ import annotations

import json

from structural_observability import MeshRecord, SOAConfig, run_soa


def build_tiny_mesh() -> MeshRecord:
    return MeshRecord(
        time_index="toy_t0",
        nodes=["root", "child", "peer"],
        directed_edges=[("root", "child"), ("root", "peer")],
        edge_weights=[1.0, 0.25],
        telemetry_matrix=[[0.1, 0.0], [4.0, 0.2], [0.3, 0.0]],
        metadata={"true_root": "root", "diagnostic_potential": [0.0, 1.0, 0.25]},
    )


def main() -> None:
    result = run_soa(
        build_tiny_mesh(),
        SOAConfig(alpha=1.0, topology_mode="reverse", topology_k=2, telemetry_k=2, diffusion_steps=1, seed=0),
    )
    print(
        json.dumps(
            {
                "top1": result.ranking_record.top_k["top1"],
                "true_root": result.ranking_record.true_root_if_known,
                "calibration": result.calibration_record.to_dict(),
                "claim_rung": result.control_report.highest_supported_rung.value,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
