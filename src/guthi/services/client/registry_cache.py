"""A local copy of every expert announcement, so routing never waits for a DHT lookup."""

import structlog
from pydantic import ValidationError

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.registry_keys import build_experts_key
from guthi.observability import event_names
from guthi.ports.registry import Registry

logger = structlog.get_logger()


class RegistryCache:
    """Reads experts/<type> for every catalogue type; refreshed every 2 s by the runtime."""

    def __init__(self, registry: Registry, catalogue: ExpertCatalogue) -> None:
        self._registry = registry
        self._catalogue = catalogue
        self._announcements: list[ExpertAnnouncement] = []

    def list_announcements(self) -> list[ExpertAnnouncement]:
        """The announcements read at the last refresh."""
        return list(self._announcements)

    async def refresh(self) -> None:
        """Replace the local copy; entries that cannot be parsed are skipped with a warning."""
        announcements: list[ExpertAnnouncement] = []
        for expert_type in self._catalogue.list_expert_types():
            entries = await self._registry.get(build_experts_key(expert_type.expert_type_id))
            for subkey, value in entries.items():
                try:
                    announcements.append(ExpertAnnouncement.model_validate(value))
                except ValidationError:
                    logger.warning(event_names.CLIENT_ANNOUNCEMENT_SKIPPED, subkey=subkey)
        self._announcements = announcements
