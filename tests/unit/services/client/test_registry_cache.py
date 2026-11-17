"""Tests for RegistryCache."""

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.services.client.registry_cache import RegistryCache

from tests.factories import make_announcement, make_mvp_catalogue_types
from tests.fakes import FakeClock


async def test_copies_announcements_of_every_type_and_skips_bad_entries() -> None:
    registry = InMemoryRegistry(FakeClock())
    await registry.put("experts/math", "m", make_announcement("m", "math").model_dump(), 15)
    await registry.put("experts/combiner", "c", make_announcement("c", "combiner").model_dump(), 15)
    await registry.put("experts/code", "bad", {"node_id": "bad"}, 15)
    cache = RegistryCache(registry, ExpertCatalogue(make_mvp_catalogue_types()))

    await cache.refresh()

    assert sorted(a.node_id for a in cache.list_announcements()) == ["c", "m"]
