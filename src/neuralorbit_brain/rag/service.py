from __future__ import annotations

import hashlib
from uuid import UUID

from neuralorbit_brain.config import BrainSettings
from neuralorbit_brain.db.protocols import BrainRepository
from neuralorbit_brain.llm.client import SelfHostedAIClient
from neuralorbit_brain.rag.chunker import chunk_text
from neuralorbit_brain.schemas import IngestResponse, SourceCitation


class RAGService:
    def __init__(self, repository: BrainRepository, ai: SelfHostedAIClient,
                 settings: BrainSettings):
        self.repository = repository
        self.ai = ai
        self.settings = settings

    async def ingest_text(self, *, tenant_id: UUID, source_name: str, source_type: str,
                          source_reference: str | None, text: str) -> IngestResponse:
        if len(text) > self.settings.max_ingest_text_chars:
            raise ValueError("Document text exceeds MAX_INGEST_TEXT_CHARS")
        pieces = chunk_text(
            text,
            chunk_size=self.settings.rag_chunk_size,
            overlap=self.settings.rag_chunk_overlap,
        )
        if not pieces:
            raise ValueError("No readable text was found in the source")
        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        source_id = await self.repository.create_source(
            tenant_id, source_name, source_type, source_reference, checksum
        )
        try:
            vectors = await self.ai.embed(pieces)
            stored = await self.repository.insert_chunks(
                tenant_id, source_id, list(zip(pieces, vectors, strict=True))
            )
            await self.repository.finish_source(tenant_id, source_id, "ready", len(stored))
        except Exception as exc:
            # Do not leave an incomplete source marked as ready.
            await self.repository.finish_source(
                tenant_id, source_id, "failed", 0, type(exc).__name__
            )
            raise
        return IngestResponse(source_id=source_id, chunk_count=len(stored), status="ready")

    async def delete_source(self, *, tenant_id: UUID, source_id: UUID) -> bool:
        # The database foreign key removes this source's chunks in the same transaction.
        return await self.repository.delete_source(tenant_id, source_id)

    async def retrieve(self, *, tenant_id: UUID, query: str,
                       top_k: int | None = None) -> list[SourceCitation]:
        vector = (await self.ai.embed([query]))[0]
        rows = await self.repository.search_chunks(
            tenant_id, vector, top_k or self.settings.rag_top_k
        )
        return [
            SourceCitation(
                source_id=row["source_id"],
                source_name=row["source_name"],
                chunk_id=row["chunk_id"],
                excerpt=row["content"][:700],
                relevance=float(row["relevance"]),
            )
            for row in rows
        ]
