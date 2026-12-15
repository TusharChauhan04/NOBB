from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncIterator
from uuid import UUID, uuid4

try:
    import asyncpg
except ImportError:  # Optional when the project uses its existing database.q() adapter.
    asyncpg = None  # type: ignore[assignment]

from neuralorbit_brain.schemas import (
    ActionProposalRecord,
    BusinessBrainConfig,
    BusinessBrainRecord,
    DecisionRecord,
    LearningExample,
    ModuleName,
)


class PostgresBrainRepository:
    """PostgreSQL/pgvector repository.

    Every operation sets a transaction-local tenant context and also includes an
    explicit tenant_id predicate. Use a database role that does not bypass RLS.
    """

    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    @asynccontextmanager
    async def _tenant_connection(self, tenant_id: UUID) -> AsyncIterator[asyncpg.Connection]:
        async with self.pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", str(tenant_id)
                )
                yield connection

    async def save_brain(self, tenant_id: UUID, config: BusinessBrainConfig) -> BusinessBrainRecord:
        async with self._tenant_connection(tenant_id) as conn:
            row = await conn.fetchrow(
                """INSERT INTO public.neuralorbit_brain_configs
                   (tenant_id, config, status)
                   VALUES ($1, $2::jsonb, 'onboarding')
                   ON CONFLICT (tenant_id) DO UPDATE SET
                     config = EXCLUDED.config,
                     updated_at = now()
                   RETURNING tenant_id, config, status, created_at, updated_at""",
                tenant_id, json.dumps(config.model_dump(mode="json")),
            )
        return _brain_from_row(row)

    async def get_brain(self, tenant_id: UUID) -> BusinessBrainRecord | None:
        async with self._tenant_connection(tenant_id) as conn:
            row = await conn.fetchrow(
                """SELECT tenant_id, config, status, created_at, updated_at
                   FROM public.neuralorbit_brain_configs WHERE tenant_id = $1""",
                tenant_id,
            )
        return _brain_from_row(row) if row else None

    async def create_source(self, tenant_id: UUID, name: str, source_type: str,
                            source_reference: str | None, checksum: str) -> UUID:
        source_id = uuid4()
        async with self._tenant_connection(tenant_id) as conn:
            await conn.execute(
                """INSERT INTO public.neuralorbit_brain_sources
                   (id, tenant_id, source_name, source_type, source_reference, checksum, status)
                   VALUES ($1, $2, $3, $4, $5, $6, 'processing')""",
                source_id, tenant_id, name, source_type, source_reference, checksum,
            )
        return source_id

    async def finish_source(self, tenant_id: UUID, source_id: UUID, status: str,
                            chunk_count: int, error: str | None = None) -> None:
        async with self._tenant_connection(tenant_id) as conn:
            await conn.execute(
                """UPDATE public.neuralorbit_brain_sources
                   SET status=$3, chunk_count=$4, error_message=$5, updated_at=now()
                   WHERE tenant_id=$1 AND id=$2""",
                tenant_id, source_id, status, chunk_count, error,
            )

    async def delete_source(self, tenant_id: UUID, source_id: UUID) -> bool:
        async with self._tenant_connection(tenant_id) as conn:
            result = await conn.execute(
                "DELETE FROM public.neuralorbit_brain_sources WHERE tenant_id=$1 AND id=$2",
                tenant_id, source_id,
            )
        return result.endswith("1")

    async def insert_chunks(self, tenant_id: UUID, source_id: UUID,
                            chunks: list[tuple[str, list[float]]]) -> list[UUID]:
        ids: list[UUID] = []
        async with self._tenant_connection(tenant_id) as conn:
            for index, (content, embedding) in enumerate(chunks):
                chunk_id = uuid4()
                await conn.execute(
                    """INSERT INTO public.neuralorbit_brain_chunks
                       (id, tenant_id, source_id, chunk_index, content, embedding)
                       VALUES ($1, $2, $3, $4, $5, $6::text::extensions.vector)""",
                    chunk_id, tenant_id, source_id, index, content, _vector_text(embedding),
                )
                ids.append(chunk_id)
        return ids

    async def search_chunks(self, tenant_id: UUID, embedding: list[float],
                            limit: int) -> list[dict[str, Any]]:
        async with self._tenant_connection(tenant_id) as conn:
            rows = await conn.fetch(
                """SELECT c.id AS chunk_id, c.source_id, c.content,
                          s.source_name,
                          (1 - (c.embedding <=> $2::text::extensions.vector))::float8 AS relevance
                   FROM public.neuralorbit_brain_chunks c
                   JOIN public.neuralorbit_brain_sources s
                     ON s.id=c.source_id AND s.tenant_id=c.tenant_id
                   WHERE c.tenant_id=$1 AND s.tenant_id=$1 AND s.status='ready'
                   ORDER BY c.embedding <=> $2::text::extensions.vector
                   LIMIT $3""",
                tenant_id, _vector_text(embedding), limit,
            )
        return [dict(row) for row in rows]

    async def create_decision(self, record: DecisionRecord) -> UUID:
        async with self._tenant_connection(record.tenant_id) as conn:
            await conn.execute(
                """INSERT INTO public.neuralorbit_brain_decisions
                   (id, tenant_id, user_id, module, question, result, source_ids, model_name)
                   VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7,$8)""",
                record.decision_id, record.tenant_id, record.user_id, record.module.value,
                record.question, json.dumps(record.result, default=str), record.source_ids,
                record.model_name,
            )
        return record.decision_id

    async def get_decision(self, tenant_id: UUID, decision_id: UUID) -> DecisionRecord | None:
        async with self._tenant_connection(tenant_id) as conn:
            row = await conn.fetchrow(
                """SELECT id, tenant_id, user_id, module, question, result, source_ids,
                          model_name, created_at
                   FROM public.neuralorbit_brain_decisions
                   WHERE tenant_id=$1 AND id=$2""",
                tenant_id, decision_id,
            )
        if not row:
            return None
        return DecisionRecord(
            decision_id=row["id"], tenant_id=row["tenant_id"], user_id=row["user_id"],
            module=ModuleName(row["module"]), question=row["question"],
            result=_json_value(row["result"]), source_ids=list(row["source_ids"]),
            model_name=row["model_name"], created_at=row["created_at"],
        )

    async def create_action(self, action: ActionProposalRecord) -> UUID:
        async with self._tenant_connection(action.tenant_id) as conn:
            await conn.execute(
                """INSERT INTO public.neuralorbit_brain_actions
                   (id, tenant_id, decision_id, action_name, arguments, reason, risk,
                    status, created_by)
                   VALUES ($1,$2,$3,$4,$5::jsonb,$6,$7,$8,$9)""",
                action.action_id, action.tenant_id, action.decision_id, action.action_name,
                json.dumps(action.arguments), action.reason, action.risk, action.status,
                action.created_by,
            )
        return action.action_id

    async def get_action(self, tenant_id: UUID, action_id: UUID) -> ActionProposalRecord | None:
        async with self._tenant_connection(tenant_id) as conn:
            row = await conn.fetchrow(
                """SELECT id, tenant_id, decision_id, action_name, arguments, reason, risk,
                          status, created_by, approved_by, execution_result, created_at
                   FROM public.neuralorbit_brain_actions WHERE tenant_id=$1 AND id=$2""",
                tenant_id, action_id,
            )
        if not row:
            return None
        return ActionProposalRecord(
            action_id=row["id"], tenant_id=row["tenant_id"], decision_id=row["decision_id"],
            action_name=row["action_name"], arguments=_json_value(row["arguments"]),
            reason=row["reason"], risk=row["risk"], status=row["status"],
            created_by=row["created_by"], approved_by=row["approved_by"],
            execution_result=_json_value(row["execution_result"]) if row["execution_result"] else None,
            created_at=row["created_at"],
        )

    async def transition_action(self, tenant_id: UUID, action_id: UUID, expected: str,
                                new_status: str, actor_id: UUID | None = None,
                                result: dict[str, Any] | None = None) -> bool:
        async with self._tenant_connection(tenant_id) as conn:
            row = await conn.fetchrow(
                """UPDATE public.neuralorbit_brain_actions
                   SET status=$4,
                       approved_by=CASE WHEN $4='approved' THEN $5 ELSE approved_by END,
                       execution_result=CASE WHEN $6::jsonb IS NULL THEN execution_result ELSE $6::jsonb END,
                       updated_at=now()
                   WHERE tenant_id=$1 AND id=$2 AND status=$3
                   RETURNING id""",
                tenant_id, action_id, expected, new_status, actor_id,
                json.dumps(result) if result is not None else None,
            )
        return row is not None

    async def create_feedback(self, tenant_id: UUID, user_id: UUID, decision_id: UUID,
                              verdict: str, reason: str | None, outcome_reference: str | None,
                              outcome_verified: bool, reward_reference: str | None) -> UUID:
        feedback_id = uuid4()
        async with self._tenant_connection(tenant_id) as conn:
            await conn.execute(
                """INSERT INTO public.neuralorbit_brain_learning_events
                   (id, tenant_id, user_id, decision_id, verdict, reason,
                    outcome_reference, outcome_verified, reward_reference)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)""",
                feedback_id, tenant_id, user_id, decision_id, verdict, reason,
                outcome_reference, outcome_verified, reward_reference,
            )
        return feedback_id

    async def list_verified_learning(self, tenant_id: UUID, limit: int) -> list[LearningExample]:
        async with self._tenant_connection(tenant_id) as conn:
            rows = await conn.fetch(
                """SELECT verdict, reason, outcome_reference, reward_reference, created_at
                   FROM public.neuralorbit_brain_learning_events
                   WHERE tenant_id=$1 AND outcome_verified=true
                   ORDER BY created_at DESC LIMIT $2""",
                tenant_id, limit,
            )
        return [LearningExample(**dict(row)) for row in rows]


def _vector_text(values: list[float]) -> str:
    if not values or any(not isinstance(v, (int, float)) for v in values):
        raise ValueError("Embedding must be a non-empty list of numbers")
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _brain_from_row(row: asyncpg.Record) -> BusinessBrainRecord:
    raw = _json_value(row["config"])
    return BusinessBrainRecord(
        tenant_id=row["tenant_id"], config=BusinessBrainConfig.model_validate(raw),
        status=row["status"], created_at=row["created_at"], updated_at=row["updated_at"],
    )
