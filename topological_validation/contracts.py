"""Method-agnostic inference and topology-validation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping, Protocol


ParameterMapping = Mapping[str, Any]


@dataclass(slots=True)
class InferenceResult:
    """Common return type for least squares, WENDy, PINN, and later methods."""

    method: str
    parameters: ParameterMapping
    converged: bool
    runtime_seconds: float | None = None
    objective: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class TopologyBackend(Protocol):
    """Map continuous parameters to nested DSGRN classifications.

    The production backend is DSGRN; tests may use a test double. Signature keys
    must be hashable and invariant under irrelevant internal numbering. Optional
    levels return ``None`` when the backend does not provide them.
    """

    def region_index(self, parameters: ParameterMapping) -> int | None:
        """Return the discrete parameter-region identifier, if admissible."""

    def morse_signature(self, region_index: int) -> Hashable:
        """Return a canonical Conley--Morse signature key."""

    def continuation_class(self, region_index: int) -> Hashable | None:
        """Return a certified continuation class, when available."""

    def connection_signature(self, region_index: int) -> Hashable | None:
        """Return canonical connection data, possibly a set of matrices."""

    def phenotype(self, region_index: int) -> Hashable | None:
        """Return a deliberately coarse dynamical phenotype, if defined."""


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Nested validation outcomes for one inferred parameter set."""

    target_region: int | None
    inferred_region: int | None
    exact_region_match: bool
    morse_signature_match: bool | None
    continuation_class_match: bool | None
    connection_signature_match: bool | None
    phenotype_match: bool | None

    @property
    def inferred_is_admissible(self) -> bool:
        """Whether the inferred parameters map to a backend region."""

        return self.inferred_region is not None


def _optional_match(left: Hashable | None, right: Hashable | None) -> bool | None:
    if left is None or right is None:
        return None
    return left == right


def validate_parameters(
    backend: TopologyBackend,
    target: ParameterMapping,
    inferred: ParameterMapping,
) -> ValidationResult:
    """Compare target and inferred parameters through the validation hierarchy."""

    target_region = backend.region_index(target)
    inferred_region = backend.region_index(inferred)

    if target_region is None:
        raise ValueError("Target parameters are not admissible for the topology backend")

    exact_match = inferred_region == target_region
    if inferred_region is None:
        return ValidationResult(
            target_region=target_region,
            inferred_region=None,
            exact_region_match=False,
            morse_signature_match=None,
            continuation_class_match=None,
            connection_signature_match=None,
            phenotype_match=None,
        )

    target_morse = backend.morse_signature(target_region)
    inferred_morse = backend.morse_signature(inferred_region)
    target_continuation = backend.continuation_class(target_region)
    inferred_continuation = backend.continuation_class(inferred_region)
    target_connection = backend.connection_signature(target_region)
    inferred_connection = backend.connection_signature(inferred_region)
    target_phenotype = backend.phenotype(target_region)
    inferred_phenotype = backend.phenotype(inferred_region)

    return ValidationResult(
        target_region=target_region,
        inferred_region=inferred_region,
        exact_region_match=exact_match,
        morse_signature_match=target_morse == inferred_morse,
        continuation_class_match=_optional_match(
            target_continuation, inferred_continuation
        ),
        connection_signature_match=_optional_match(
            target_connection, inferred_connection
        ),
        phenotype_match=_optional_match(target_phenotype, inferred_phenotype),
    )
