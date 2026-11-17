"""Lookups over the expert types of the catalogue, in catalogue order."""

from collections.abc import Sequence

from guthi.domain.models.expert_type import ExpertRole, ExpertType
from guthi.domain.models.identifiers import ExpertTypeId

# The type added as a second opinion and tried first as a replacement.
GENERAL_EXPERT_TYPE_ID = ExpertTypeId("general")


class ExpertCatalogue:
    """The fixed list of expert types every node ships with."""

    def __init__(self, expert_types: Sequence[ExpertType]) -> None:
        if not expert_types:
            raise ValueError("the expert catalogue is empty")
        self._expert_types = list(expert_types)
        self._by_id: dict[ExpertTypeId, ExpertType] = {}
        for expert_type in self._expert_types:
            if expert_type.expert_type_id in self._by_id:
                raise ValueError(f"duplicate expert type id: {expert_type.expert_type_id}")
            self._by_id[expert_type.expert_type_id] = expert_type

    def get_expert_type(self, expert_type_id: ExpertTypeId) -> ExpertType:
        """Return the type with this id; raise KeyError if it is not in the catalogue."""
        try:
            return self._by_id[expert_type_id]
        except KeyError:
            raise KeyError(f"unknown expert type: {expert_type_id}") from None

    def has_expert_type(self, expert_type_id: ExpertTypeId) -> bool:
        """Return whether the catalogue contains this type."""
        return expert_type_id in self._by_id

    def list_expert_types(self) -> list[ExpertType]:
        """Return every type, experts and combiners, in catalogue order."""
        return list(self._expert_types)

    def list_experts(self) -> list[ExpertType]:
        """Return the types that answer questions, in catalogue order."""
        return [t for t in self._expert_types if t.role is ExpertRole.EXPERT]

    def list_combiners(self) -> list[ExpertType]:
        """Return the types that combine answers, in catalogue order."""
        return [t for t in self._expert_types if t.role is ExpertRole.COMBINER]

    def compute_smallest_memory_gb(self) -> float:
        """Return the memory of the smallest variant of any type."""
        return min(variant.memory_gb for t in self._expert_types for variant in t.variants)
