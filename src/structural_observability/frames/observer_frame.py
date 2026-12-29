from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


GEOMETRY_SPEC_SCHEMA_VERSION = "soa-geometry-spec.v1.0"
OBSERVER_FRAME_SPEC_SCHEMA_VERSION = "soa-observer-frame-spec.v1.0"
AUTHORITY_NO_AUTHORITY = "NO_AUTHORITY"
GEOMETRY_KINDS = frozenset(
    {"graph_discrete", "vector_euclidean", "riemannian_intrinsic"}
)
RESOLUTION_MODES = frozenset(
    {"pinned", "advisory", "shadow_only", "activated"}
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_GENERIC_FAILURE_CLASSES = frozenset({"*", "all", "any", "generic"})


def _require_nonempty_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _freeze_json(value: Any, *, field_name: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must contain only finite numbers")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(
                    f"{field_name} must contain only non-empty string keys"
                )
            frozen[key] = _freeze_json(
                item,
                field_name=f"{field_name}.{key}",
            )
        return MappingProxyType(frozen)
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return tuple(
            _freeze_json(item, field_name=f"{field_name}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(
        f"{field_name} contains a non-JSON value of type "
        f"{type(value).__name__}"
    )


def _freeze_mapping(value: object, *, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    return _freeze_json(value, field_name=field_name)


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _thaw_json(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _normalize_string_sequence(
    value: object,
    *,
    field_name: str,
    minimum: int = 0,
    sort_values: bool = False,
) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray)
    ):
        raise TypeError(f"{field_name} must be a sequence of strings")
    normalized = tuple(
        _require_nonempty_string(item, field_name=field_name) for item in value
    )
    if len(normalized) < minimum:
        raise ValueError(f"{field_name} must contain at least {minimum} item(s)")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field_name} must not contain duplicates")
    return tuple(sorted(normalized)) if sort_values else normalized


def _require_mapping_keys(
    value: Mapping[str, Any],
    required: set[str],
    *,
    field_name: str,
) -> None:
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"{field_name} is missing required fields: {missing}")


def _require_payload_fields(
    payload: Mapping[str, Any],
    expected: set[str],
    *,
    record_name: str,
) -> None:
    missing = sorted(expected - set(payload))
    extra = sorted(set(payload) - expected)
    if missing or extra:
        raise ValueError(
            f"{record_name} fields do not match the contract: "
            f"missing={missing}, extra={extra}"
        )


@dataclass(frozen=True, slots=True)
class GeometrySpec:
    """Immutable geometry declaration; it does not implement geometry."""

    geometry_kind: str
    backend_id: str
    backend_version: str
    capability_requirements: tuple[str, ...]
    coordinate_domain: Mapping[str, Any]
    validity_domain: Mapping[str, Any]
    metric_spec: Mapping[str, Any] | None = None
    connection_spec: Mapping[str, Any] | None = None
    path_policy: Mapping[str, Any] | None = None
    curvature_spec: Mapping[str, Any] | None = None
    estimator_ref: str | None = None
    estimator_digest: str | None = None
    calibration_ref: str | None = None
    invalidation_conditions: tuple[str, ...] = ()
    schema_version: str = GEOMETRY_SPEC_SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if self.schema_version != GEOMETRY_SPEC_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported geometry schema version: {self.schema_version!r}"
            )
        if self.geometry_kind not in GEOMETRY_KINDS:
            raise ValueError(f"unsupported geometry kind: {self.geometry_kind!r}")
        _require_nonempty_string(self.backend_id, field_name="backend_id")
        _require_nonempty_string(
            self.backend_version,
            field_name="backend_version",
        )
        capabilities = _normalize_string_sequence(
            self.capability_requirements,
            field_name="capability_requirements",
            minimum=1,
            sort_values=True,
        )
        invalidation_conditions = _normalize_string_sequence(
            self.invalidation_conditions,
            field_name="invalidation_conditions",
            sort_values=True,
        )
        object.__setattr__(self, "capability_requirements", capabilities)
        object.__setattr__(
            self,
            "invalidation_conditions",
            invalidation_conditions,
        )

        for field_name in ("coordinate_domain", "validity_domain"):
            frozen = _freeze_mapping(
                getattr(self, field_name),
                field_name=field_name,
            )
            if not frozen:
                raise ValueError(f"{field_name} must not be empty")
            object.__setattr__(self, field_name, frozen)
        for field_name in (
            "metric_spec",
            "connection_spec",
            "path_policy",
            "curvature_spec",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _freeze_mapping(value, field_name=field_name),
                )

        if (self.estimator_ref is None) != (self.estimator_digest is None):
            raise ValueError(
                "estimator_ref and estimator_digest must be declared together"
            )
        if self.estimator_ref is not None:
            _require_nonempty_string(
                self.estimator_ref,
                field_name="estimator_ref",
            )
            if _SHA256_PATTERN.fullmatch(self.estimator_digest or "") is None:
                raise ValueError("estimator_digest must be a lowercase SHA-256")
        if self.calibration_ref is not None:
            _require_nonempty_string(
                self.calibration_ref,
                field_name="calibration_ref",
            )

        if self.geometry_kind == "riemannian_intrinsic":
            self._validate_intrinsic_contract()
        if self.curvature_spec is not None:
            _require_mapping_keys(
                self.curvature_spec,
                {"uncertainty", "calibration_domain"},
                field_name="curvature_spec",
            )
            if (
                self.estimator_ref is None
                or self.estimator_digest is None
                or self.calibration_ref is None
            ):
                raise ValueError(
                    "curvature requests require estimator and calibration references"
                )

        object.__setattr__(
            self,
            "content_digest",
            _sha256(_canonical_bytes(self._content_dict())),
        )

    def _validate_intrinsic_contract(self) -> None:
        if self.metric_spec is None:
            raise ValueError("riemannian_intrinsic requires metric_spec")
        if self.connection_spec is None:
            raise ValueError("riemannian_intrinsic requires connection_spec")
        if self.path_policy is None:
            raise ValueError("riemannian_intrinsic requires path_policy")
        _require_mapping_keys(
            self.metric_spec,
            {"constructor", "positive_definiteness_policy"},
            field_name="metric_spec",
        )
        _require_mapping_keys(
            self.connection_spec,
            {"type", "assumptions"},
            field_name="connection_spec",
        )
        _require_mapping_keys(
            self.path_policy,
            {
                "selection_rule",
                "cut_locus_policy",
                "singularity_policy",
                "disconnected_policy",
                "nonconvergence_policy",
            },
            field_name="path_policy",
        )
        _require_mapping_keys(
            self.validity_domain,
            {"manifold_status"},
            field_name="validity_domain",
        )
        if self.validity_domain["manifold_status"] not in {
            "model_assumption",
            "bounded_empirical_result",
        }:
            raise ValueError(
                "validity_domain.manifold_status must declare a model "
                "assumption or bounded empirical result"
            )
    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "geometry_kind": self.geometry_kind,
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "capability_requirements": list(self.capability_requirements),
            "coordinate_domain": _thaw_json(self.coordinate_domain),
            "metric_spec": _thaw_json(self.metric_spec),
            "connection_spec": _thaw_json(self.connection_spec),
            "path_policy": _thaw_json(self.path_policy),
            "curvature_spec": _thaw_json(self.curvature_spec),
            "validity_domain": _thaw_json(self.validity_domain),
            "estimator_ref": self.estimator_ref,
            "estimator_digest": self.estimator_digest,
            "calibration_ref": self.calibration_ref,
            "invalidation_conditions": list(self.invalidation_conditions),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "content_digest": self.content_digest}

    def to_json(self) -> str:
        return _canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GeometrySpec:
        fields = {
            "schema_version",
            "geometry_kind",
            "backend_id",
            "backend_version",
            "capability_requirements",
            "coordinate_domain",
            "metric_spec",
            "connection_spec",
            "path_policy",
            "curvature_spec",
            "validity_domain",
            "estimator_ref",
            "estimator_digest",
            "calibration_ref",
            "invalidation_conditions",
            "content_digest",
        }
        _require_payload_fields(payload, fields, record_name="GeometrySpec")
        spec = cls(
            schema_version=payload["schema_version"],
            geometry_kind=payload["geometry_kind"],
            backend_id=payload["backend_id"],
            backend_version=payload["backend_version"],
            capability_requirements=payload["capability_requirements"],
            coordinate_domain=payload["coordinate_domain"],
            metric_spec=payload["metric_spec"],
            connection_spec=payload["connection_spec"],
            path_policy=payload["path_policy"],
            curvature_spec=payload["curvature_spec"],
            validity_domain=payload["validity_domain"],
            estimator_ref=payload["estimator_ref"],
            estimator_digest=payload["estimator_digest"],
            calibration_ref=payload["calibration_ref"],
            invalidation_conditions=payload["invalidation_conditions"],
        )
        if payload["content_digest"] != spec.content_digest:
            raise ValueError("GeometrySpec content_digest mismatch")
        return spec


@dataclass(frozen=True, slots=True)
class ObserverFrameSpec:
    """Immutable authoring declaration for a future SOA v1 compiler."""

    frame_id: str
    system_ref: str
    scope: Mapping[str, Any]
    time_spec: Mapping[str, Any]
    query_ref: str
    projection_spec: Mapping[str, Any]
    affinity_spec: Mapping[str, Any]
    representation_spec: Mapping[str, Any]
    geometry_spec: GeometrySpec
    neighborhood_spec: Mapping[str, Any]
    potential_spec: Mapping[str, Any]
    operator_family: tuple[Mapping[str, Any], ...]
    control_suite: tuple[str, ...]
    fallback_policy: Mapping[str, Any]
    numerical_policy: Mapping[str, Any]
    resolution_policy: Mapping[str, Any]
    compute_budget: Mapping[str, Any]
    uncertainty_spec: Mapping[str, Any]
    missingness_policy: Mapping[str, Any]
    lineage_refs: tuple[str, ...]
    evidence_ceiling: str
    schema_version: str = OBSERVER_FRAME_SPEC_SCHEMA_VERSION
    authority: str = AUTHORITY_NO_AUTHORITY
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if self.schema_version != OBSERVER_FRAME_SPEC_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported observer-frame schema version: "
                f"{self.schema_version!r}"
            )
        if self.authority != AUTHORITY_NO_AUTHORITY:
            raise ValueError("ObserverFrameSpec authority must be NO_AUTHORITY")
        for field_name in (
            "frame_id",
            "system_ref",
            "query_ref",
            "evidence_ceiling",
        ):
            _require_nonempty_string(
                getattr(self, field_name),
                field_name=field_name,
            )
        if not isinstance(self.geometry_spec, GeometrySpec):
            raise TypeError("geometry_spec must be a GeometrySpec")

        mapping_fields = (
            "scope",
            "time_spec",
            "projection_spec",
            "affinity_spec",
            "representation_spec",
            "neighborhood_spec",
            "potential_spec",
            "fallback_policy",
            "numerical_policy",
            "resolution_policy",
            "compute_budget",
            "uncertainty_spec",
            "missingness_policy",
        )
        for field_name in mapping_fields:
            frozen = _freeze_mapping(
                getattr(self, field_name),
                field_name=field_name,
            )
            if not frozen:
                raise ValueError(f"{field_name} must not be empty")
            object.__setattr__(self, field_name, frozen)

        operators = _freeze_json(
            self.operator_family,
            field_name="operator_family",
        )
        if not operators:
            raise ValueError("operator_family must contain at least one operator")
        for index, operator in enumerate(operators):
            if not isinstance(operator, Mapping):
                raise TypeError(f"operator_family[{index}] must be a mapping")
            _require_mapping_keys(
                operator,
                {"name", "kind"},
                field_name=f"operator_family[{index}]",
            )
            _require_nonempty_string(
                operator["name"],
                field_name=f"operator_family[{index}].name",
            )
            _require_nonempty_string(
                operator["kind"],
                field_name=f"operator_family[{index}].kind",
            )
        object.__setattr__(self, "operator_family", operators)
        object.__setattr__(
            self,
            "control_suite",
            _normalize_string_sequence(
                self.control_suite,
                field_name="control_suite",
                minimum=1,
            ),
        )
        object.__setattr__(
            self,
            "lineage_refs",
            _normalize_string_sequence(
                self.lineage_refs,
                field_name="lineage_refs",
                sort_values=True,
            ),
        )

        self._validate_fallback_policy()
        self._validate_resolution_policy()
        object.__setattr__(
            self,
            "content_digest",
            _sha256(_canonical_bytes(self._content_dict())),
        )

    def _validate_fallback_policy(self) -> None:
        _require_payload_fields(
            self.fallback_policy,
            {"default", "routes"},
            record_name="fallback_policy",
        )
        if self.fallback_policy.get("default") != "fail_closed":
            raise ValueError("fallback_policy.default must be fail_closed")
        routes = self.fallback_policy.get("routes")
        if not isinstance(routes, tuple):
            raise ValueError("fallback_policy.routes must be an array")
        for index, route in enumerate(routes):
            if not isinstance(route, Mapping):
                raise ValueError(f"fallback_policy.routes[{index}] is invalid")
            _require_payload_fields(
                route,
                {"failure_classes", "target"},
                record_name=f"fallback_policy.routes[{index}]",
            )
            failure_classes = route["failure_classes"]
            if not isinstance(failure_classes, tuple) or not failure_classes:
                raise ValueError(
                    f"fallback_policy.routes[{index}].failure_classes "
                    "must be a non-empty array"
                )
            normalized = {
                _require_nonempty_string(
                    item,
                    field_name=(
                        f"fallback_policy.routes[{index}].failure_classes"
                    ),
                ).lower()
                for item in failure_classes
            }
            if len(normalized) != len(failure_classes):
                raise ValueError(
                    f"fallback_policy.routes[{index}].failure_classes "
                    "must not contain duplicates"
                )
            if normalized & _GENERIC_FAILURE_CLASSES:
                raise ValueError("generic fallback failure classes are prohibited")
            _require_nonempty_string(
                route["target"],
                field_name=f"fallback_policy.routes[{index}].target",
            )

    def _validate_resolution_policy(self) -> None:
        mode = self.resolution_policy.get("mode")
        if mode not in RESOLUTION_MODES:
            raise ValueError(f"unsupported resolution policy mode: {mode!r}")
        if mode == "pinned":
            pinned = self.resolution_policy.get("pinned_geometry_kind")
            if pinned != self.geometry_spec.geometry_kind:
                raise ValueError(
                    "pinned resolution must match geometry_spec.geometry_kind"
                )

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "frame_id": self.frame_id,
            "system_ref": self.system_ref,
            "scope": _thaw_json(self.scope),
            "time_spec": _thaw_json(self.time_spec),
            "query_ref": self.query_ref,
            "projection_spec": _thaw_json(self.projection_spec),
            "affinity_spec": _thaw_json(self.affinity_spec),
            "representation_spec": _thaw_json(self.representation_spec),
            "geometry_spec": self.geometry_spec.to_dict(),
            "neighborhood_spec": _thaw_json(self.neighborhood_spec),
            "potential_spec": _thaw_json(self.potential_spec),
            "operator_family": _thaw_json(self.operator_family),
            "control_suite": list(self.control_suite),
            "fallback_policy": _thaw_json(self.fallback_policy),
            "numerical_policy": _thaw_json(self.numerical_policy),
            "resolution_policy": _thaw_json(self.resolution_policy),
            "compute_budget": _thaw_json(self.compute_budget),
            "uncertainty_spec": _thaw_json(self.uncertainty_spec),
            "missingness_policy": _thaw_json(self.missingness_policy),
            "lineage_refs": list(self.lineage_refs),
            "evidence_ceiling": self.evidence_ceiling,
            "authority": self.authority,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "content_digest": self.content_digest}

    def to_json(self) -> str:
        return _canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ObserverFrameSpec:
        fields = {
            "schema_version",
            "frame_id",
            "system_ref",
            "scope",
            "time_spec",
            "query_ref",
            "projection_spec",
            "affinity_spec",
            "representation_spec",
            "geometry_spec",
            "neighborhood_spec",
            "potential_spec",
            "operator_family",
            "control_suite",
            "fallback_policy",
            "numerical_policy",
            "resolution_policy",
            "compute_budget",
            "uncertainty_spec",
            "missingness_policy",
            "lineage_refs",
            "evidence_ceiling",
            "authority",
            "content_digest",
        }
        _require_payload_fields(payload, fields, record_name="ObserverFrameSpec")
        geometry_payload = payload["geometry_spec"]
        if not isinstance(geometry_payload, Mapping):
            raise TypeError("geometry_spec must be an object")
        spec = cls(
            schema_version=payload["schema_version"],
            frame_id=payload["frame_id"],
            system_ref=payload["system_ref"],
            scope=payload["scope"],
            time_spec=payload["time_spec"],
            query_ref=payload["query_ref"],
            projection_spec=payload["projection_spec"],
            affinity_spec=payload["affinity_spec"],
            representation_spec=payload["representation_spec"],
            geometry_spec=GeometrySpec.from_dict(geometry_payload),
            neighborhood_spec=payload["neighborhood_spec"],
            potential_spec=payload["potential_spec"],
            operator_family=payload["operator_family"],
            control_suite=payload["control_suite"],
            fallback_policy=payload["fallback_policy"],
            numerical_policy=payload["numerical_policy"],
            resolution_policy=payload["resolution_policy"],
            compute_budget=payload["compute_budget"],
            uncertainty_spec=payload["uncertainty_spec"],
            missingness_policy=payload["missingness_policy"],
            lineage_refs=payload["lineage_refs"],
            evidence_ceiling=payload["evidence_ceiling"],
            authority=payload["authority"],
        )
        if payload["content_digest"] != spec.content_digest:
            raise ValueError("ObserverFrameSpec content_digest mismatch")
        return spec
