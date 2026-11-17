"""Tests for RoleResolver."""

import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.node_profile import Role
from guthi.domain.placement.fit_checker import FitChecker
from guthi.services.node.role_resolver import RoleResolver

from tests.factories import make_host, make_mvp_catalogue_types


@pytest.fixture
def resolver() -> RoleResolver:
    return RoleResolver(ExpertCatalogue(make_mvp_catalogue_types()), FitChecker(14.0, 6.0))


def test_shares_when_owner_allows_and_an_expert_fits(resolver: RoleResolver) -> None:
    roles = resolver.resolve_roles("auto", make_host("a"), is_coordinator=False)

    assert roles == frozenset({Role.CLIENT, Role.HOST})


def test_stays_client_only_when_nothing_fits(resolver: RoleResolver) -> None:
    slow = make_host("a", tokens_per_s=5)

    assert resolver.resolve_roles("auto", slow, is_coordinator=False) == frozenset({Role.CLIENT})


def test_never_hosts_when_owner_does_not_share(resolver: RoleResolver) -> None:
    profile = make_host("a").model_copy(update={"share": False})

    assert resolver.resolve_roles("auto", profile, is_coordinator=True) == frozenset(
        {Role.CLIENT, Role.COORDINATOR}
    )


def test_configured_roles_win_and_always_include_client(resolver: RoleResolver) -> None:
    roles = resolver.resolve_roles(frozenset({Role.HOST}), make_host("a", tokens_per_s=5), False)

    assert roles == frozenset({Role.CLIENT, Role.HOST})
