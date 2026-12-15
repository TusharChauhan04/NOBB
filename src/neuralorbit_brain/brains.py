from __future__ import annotations

from uuid import UUID

from neuralorbit_brain.db.protocols import BrainRepository
from neuralorbit_brain.schemas import BusinessBrainConfig, BusinessBrainRecord


class BusinessBrainService:
    def __init__(self, repository: BrainRepository):
        self.repository = repository

    async def provision(self, tenant_id: UUID, config: BusinessBrainConfig) -> BusinessBrainRecord:
        # The tenant ID must come from the backend's verified auth/workspace context.
        return await self.repository.save_brain(tenant_id, config)

    async def get(self, tenant_id: UUID) -> BusinessBrainRecord | None:
        return await self.repository.get_brain(tenant_id)
