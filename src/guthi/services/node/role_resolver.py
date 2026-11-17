"""Decide which roles this node takes: always client, host if sharing and something fits."""

from typing import Literal

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.node_profile import NodeProfile, Role
from guthi.domain.placement.fit_checker import FitChecker


class RoleResolver:
    """The owner decides whether to share; the system decides whether hosting makes sense."""

    def __init__(self, catalogue: ExpertCatalogue, fit_checker: FitChecker) -> None:
        self._catalogue = catalogue
        self._fit_checker = fit_checker

    def resolve_roles(
        self,
        configured_roles: Literal["auto"] | frozenset[Role],
        profile: NodeProfile,
        is_coordinator: bool,
    ) -> frozenset[Role]:
        """Return the node's roles; configured roles (experiments) win over the rules."""
        if configured_roles != "auto":
            roles = set(configured_roles) | {Role.CLIENT}
        else:
            roles = {Role.CLIENT}
            if profile.share and self._can_host_anything(profile):
                roles.add(Role.HOST)
        if is_coordinator:
            roles.add(Role.COORDINATOR)
        return frozenset(roles)

    def _can_host_anything(self, profile: NodeProfile) -> bool:
        """Whether at least one variant of any type passes the fit check."""
        return any(
            self._fit_checker.find_largest_fitting_variant(profile, expert_type) is not None
            for expert_type in self._catalogue.list_expert_types()
        )
