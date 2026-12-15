from __future__ import annotations

try:
    import asyncpg
except ImportError:  # Optional when using the existing database.q() repository adapter.
    asyncpg = None

from neuralorbit_brain.actions.gateway import ActionGateway, ActionRegistry
from neuralorbit_brain.agents.registry import AgentRegistry
from neuralorbit_brain.config import BrainSettings, get_settings
from neuralorbit_brain.db.postgres import PostgresBrainRepository
from neuralorbit_brain.db.protocols import (
    ActionAuthorizer, ActionExecutor, BrainRepository, RewardSink
)
from neuralorbit_brain.engine import BrainServices
from neuralorbit_brain.learning.service import LearningService
from neuralorbit_brain.llm.client import SelfHostedAIClient
from neuralorbit_brain.rag.service import RAGService


async def create_postgres_pool(settings: BrainSettings | None = None) -> asyncpg.Pool:
    settings = settings or get_settings()
    if asyncpg is None:
        raise RuntimeError("Install neuralorbit-brain[postgres] to use the asyncpg repository")
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required to create the PostgreSQL pool")
    return await asyncpg.create_pool(
        dsn=settings.database_url,
        min_size=settings.database_pool_min_size,
        max_size=settings.database_pool_max_size,
        command_timeout=30,
    )


def build_brain_services(
    pool: asyncpg.Pool | None = None,
    *,
    repository: BrainRepository | None = None,
    settings: BrainSettings | None = None,
    reward_sink: RewardSink | None = None,
    action_registry: ActionRegistry | None = None,
    action_executor: ActionExecutor | None = None,
    action_authorizer: ActionAuthorizer | None = None,
) -> BrainServices:
    settings = settings or get_settings()
    if repository is None:
        if pool is None:
            raise ValueError("Pass either an existing BrainRepository or a PostgreSQL pool")
        repository = PostgresBrainRepository(pool)
    ai = SelfHostedAIClient(settings)
    rag = RAGService(repository, ai, settings)
    learning = LearningService(repository, reward_sink)
    actions = ActionGateway(
        repository,
        action_registry or ActionRegistry(),
        executor=action_executor,
        authorizer=action_authorizer,
    )
    return BrainServices(
        repository=repository,
        ai=ai,
        rag=rag,
        learning=learning,
        actions=actions,
        agents=AgentRegistry(),
        settings=settings,
    )
