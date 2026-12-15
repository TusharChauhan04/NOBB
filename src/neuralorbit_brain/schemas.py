from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ModuleName(StrEnum):
    GENERAL = "general"
    CRM = "crm"
    MARKETING = "marketing"
    WEBSITE = "website"
    SHIELD = "shield"


class TenantContext(StrictModel):
    """Created by the existing backend after authentication and workspace checks.

    Never create this model from a tenant_id sent by the browser.
    """

    tenant_id: UUID
    user_id: UUID
    roles: set[str] = Field(default_factory=set)
    permissions: set[str] = Field(default_factory=set)


class BusinessBrainConfig(StrictModel):
    company_name: str = Field(min_length=1, max_length=200)
    industry: str | None = Field(default=None, max_length=120)
    business_model: str | None = Field(default=None, max_length=500)
    profile: dict[str, Any] = Field(default_factory=dict)
    goals: list[str] = Field(default_factory=list)
    policies: list[str] = Field(default_factory=list)
    enabled_modules: set[ModuleName] = Field(
        default_factory=lambda: {ModuleName.CRM, ModuleName.MARKETING, ModuleName.WEBSITE, ModuleName.SHIELD}
    )
    learning_level: Literal[10, 20, 50, 100] = 10


class BusinessBrainRecord(StrictModel):
    tenant_id: UUID
    config: BusinessBrainConfig
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    status: Literal["onboarding", "ready", "paused"] = "onboarding"


class IngestTextRequest(StrictModel):
    source_name: str = Field(min_length=1, max_length=300)
    source_type: str = Field(default="document", max_length=80)
    source_reference: str | None = Field(default=None, max_length=1000)
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Document text cannot be blank")
        return value


class IngestResponse(StrictModel):
    source_id: UUID
    chunk_count: int
    status: Literal["ready"]


class SourceDeleteResponse(StrictModel):
    source_id: UUID
    deleted: bool


class SourceCitation(StrictModel):
    source_id: UUID
    source_name: str
    chunk_id: UUID
    excerpt: str = Field(max_length=700)
    relevance: float = Field(ge=-1, le=1)


class ActionDraft(StrictModel):
    action_name: str = Field(min_length=2, max_length=120)
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(min_length=1, max_length=1000)
    risk: Literal["low", "medium", "high"] = "medium"


class ModelAnswer(StrictModel):
    result_type: Literal["answer", "recommendation", "tool_proposal", "abstain"]
    title: str = Field(default="NeuralOrbit analysis", max_length=200)
    answer: str = Field(min_length=1, max_length=12000)
    confidence: float = Field(default=0.5, ge=0, le=1)
    uncertainty: str | None = Field(default=None, max_length=2000)
    proposed_actions: list[ActionDraft] = Field(default_factory=list, max_length=8)


class BrainQueryRequest(StrictModel):
    question: str = Field(min_length=1)
    module: ModuleName = ModuleName.GENERAL
    include_sources: bool = True

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank")
        return value


class BrainQueryResponse(StrictModel):
    decision_id: UUID
    module: ModuleName
    result_type: str
    title: str
    answer: str
    confidence: float
    uncertainty: str | None
    citations: list[SourceCitation]
    proposed_action_ids: list[UUID] = Field(default_factory=list)


class FeedbackRequest(StrictModel):
    decision_id: UUID
    verdict: Literal["accepted", "rejected", "corrected"]
    reason: str | None = Field(default=None, max_length=2000)
    outcome_reference: str | None = Field(default=None, max_length=1000)
    outcome_verified: bool = False


class FeedbackResponse(StrictModel):
    feedback_id: UUID
    reward_reference: str | None
    learning_level: int
    accepted_for_learning: bool


class ActionProposalRecord(StrictModel):
    action_id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID
    decision_id: UUID
    action_name: str
    arguments: dict[str, Any]
    reason: str
    risk: str
    status: Literal["proposed", "approved", "executing", "executed", "failed"] = "proposed"
    created_by: UUID
    approved_by: UUID | None = None
    execution_result: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ActionStatusResponse(StrictModel):
    action_id: UUID
    status: str
    message: str


class DecisionRecord(StrictModel):
    decision_id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID
    user_id: UUID
    module: ModuleName
    question: str
    result: dict[str, Any]
    source_ids: list[UUID]
    model_name: str
    created_at: datetime = Field(default_factory=utc_now)


class LearningExample(StrictModel):
    verdict: str
    reason: str | None = None
    outcome_reference: str | None = None
    reward_reference: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
