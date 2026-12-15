from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from neuralorbit_brain.brains import BusinessBrainService
from neuralorbit_brain.engine import BrainServices, NeuralOrbitBrainEngine
from neuralorbit_brain.learning.service import LearningService
from neuralorbit_brain.rag.service import RAGService
from neuralorbit_brain.schemas import (
    ActionStatusResponse,
    BrainQueryRequest,
    BrainQueryResponse,
    BusinessBrainConfig,
    BusinessBrainRecord,
    FeedbackRequest,
    FeedbackResponse,
    IngestResponse,
    IngestTextRequest,
    TenantContext,
    SourceDeleteResponse,
)


def create_brain_router(
    services: BrainServices,
    get_tenant_context: Callable[..., Any],
) -> APIRouter:
    """Create routes using the existing backend's authenticated tenant dependency.

    get_tenant_context must resolve tenant_id from verified backend state. It must
    not read tenant_id from query parameters or request JSON.
    """
    router = APIRouter(tags=["NeuralOrbit Brain"])
    brain_service = BusinessBrainService(services.repository)
    rag_service: RAGService = services.rag
    learning_service: LearningService = services.learning
    engine = NeuralOrbitBrainEngine(services)

    @router.put("/business-brain", response_model=BusinessBrainRecord)
    async def provision_business_brain(
        payload: BusinessBrainConfig,
        context: TenantContext = Depends(get_tenant_context),
    ):
        _require(context, "brain:configure")
        try:
            return await brain_service.provision(context.tenant_id, payload)
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.get("/business-brain", response_model=BusinessBrainRecord)
    async def get_business_brain(context: TenantContext = Depends(get_tenant_context)):
        record = await brain_service.get(context.tenant_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Business Brain not found")
        return record

    @router.post("/knowledge/text", response_model=IngestResponse, status_code=201)
    async def ingest_text(
        payload: IngestTextRequest,
        context: TenantContext = Depends(get_tenant_context),
    ):
        _require(context, "brain:ingest")
        try:
            return await rag_service.ingest_text(
                tenant_id=context.tenant_id,
                source_name=payload.source_name,
                source_type=payload.source_type,
                source_reference=payload.source_reference,
                text=payload.text,
            )
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.delete("/knowledge/sources/{source_id}", response_model=SourceDeleteResponse)
    async def delete_source(
        source_id: UUID,
        context: TenantContext = Depends(get_tenant_context),
    ):
        _require(context, "brain:delete_knowledge")
        try:
            deleted = await rag_service.delete_source(
                tenant_id=context.tenant_id, source_id=source_id
            )
            return SourceDeleteResponse(source_id=source_id, deleted=deleted)
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.post("/query", response_model=BrainQueryResponse)
    async def query_brain(
        payload: BrainQueryRequest,
        context: TenantContext = Depends(get_tenant_context),
    ):
        _require(context, "brain:query")
        try:
            return await engine.query(context, payload)
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.post("/feedback", response_model=FeedbackResponse, status_code=201)
    async def submit_feedback(
        payload: FeedbackRequest,
        context: TenantContext = Depends(get_tenant_context),
    ):
        _require(context, "brain:feedback")
        try:
            return await learning_service.submit_feedback(context, payload)
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.post("/actions/{action_id}/approve", response_model=ActionStatusResponse)
    async def approve_action(
        action_id: UUID,
        context: TenantContext = Depends(get_tenant_context),
    ):
        try:
            message = await services.actions.approve(context, action_id)
            return ActionStatusResponse(action_id=action_id, status="approved", message=message)
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.post("/actions/{action_id}/execute", response_model=ActionStatusResponse)
    async def execute_action(
        action_id: UUID,
        context: TenantContext = Depends(get_tenant_context),
    ):
        try:
            result = await services.actions.execute(context, action_id)
            return ActionStatusResponse(
                action_id=action_id,
                status="executed",
                message="Execution completed. Review the action record for its result.",
            )
        except Exception as exc:
            raise _http_error(exc) from exc

    return router


def _require(context: TenantContext, permission: str) -> None:
    if permission not in context.permissions:
        raise HTTPException(status_code=403, detail="Permission denied")


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, LookupError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, PermissionError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=503, detail=str(exc))
    # Do not return database/model exception details to API clients.
    return HTTPException(status_code=500, detail="NeuralOrbit Brain request failed")
