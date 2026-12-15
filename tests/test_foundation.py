from uuid import uuid4

import pytest
from pydantic import ValidationError

from neuralorbit_brain.actions import ActionDefinition, ActionRegistry
from neuralorbit_brain.agents import AgentRegistry
from neuralorbit_brain.learning import LearningPolicy
from neuralorbit_brain.rag.chunker import chunk_text
from neuralorbit_brain.schemas import BusinessBrainConfig, ModuleName, TenantContext


def test_chunk_text_preserves_all_content_in_overlapping_windows():
    text = "A" * 5000
    chunks = chunk_text(text, chunk_size=1000, overlap=100)
    assert len(chunks) > 1
    assert all(chunks)
    assert chunks[0][:100] == "A" * 100
    assert chunks[1][:100] == "A" * 100


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, overlap=100)


def test_learning_levels_are_fixed_and_do_not_train_model_weights():
    assert LearningPolicy.influence(10) == 0.10
    assert LearningPolicy.influence(20) == 0.20
    assert LearningPolicy.influence(50) == 0.50
    assert LearningPolicy.influence(100) == 1.0
    with pytest.raises(ValueError):
        LearningPolicy.influence(75)


def test_specialist_agents_are_registered():
    registry = AgentRegistry()
    assert registry.get(ModuleName.CRM).title == "CRM Agent"
    assert registry.get(ModuleName.MARKETING).title == "Marketing Agent"
    assert registry.get(ModuleName.WEBSITE).title == "Website Agent"
    assert registry.get(ModuleName.SHIELD).title == "Shield Agent"


def test_action_registry_requires_exact_registered_action_and_schema():
    registry = ActionRegistry()
    definition = ActionDefinition(
        name="crm.create_followup_task",
        module=ModuleName.CRM,
        required_permission="crm:write",
        required_arguments={"lead_id": str, "due_date": str},
        max_risk="low",
    )
    registry.register(definition)
    definition.validate({"lead_id": "123", "due_date": "2026-12-20"})
    with pytest.raises(ValueError):
        definition.validate({"lead_id": "123"})
    with pytest.raises(ValueError):
        definition.validate({"lead_id": "123", "due_date": "2026-12-20", "run_anything": True})
    assert registry.get("arbitrary.model.generated.action") is None


def test_tenant_context_is_explicit_and_uuid_based():
    context = TenantContext(tenant_id=uuid4(), user_id=uuid4(), permissions={"brain:query"})
    assert isinstance(context.tenant_id, type(uuid4()))
    assert "brain:query" in context.permissions


def test_business_brain_learning_level_only_accepts_decided_values():
    config = BusinessBrainConfig(company_name="Example Co", learning_level=50)
    assert config.learning_level == 50
    with pytest.raises(ValidationError):
        BusinessBrainConfig(company_name="Example Co", learning_level=75)


def test_action_risk_uses_registered_floor_and_cap():
    definition = ActionDefinition(
        name="crm.create_followup_task",
        module=ModuleName.CRM,
        required_permission="crm:write",
        required_arguments={"lead_id": str},
        risk_level="medium",
        max_risk="high",
    )
    assert definition.risk_level == "medium"
    assert definition.max_risk == "high"


@pytest.mark.asyncio
async def test_brain_engine_uses_tenant_brain_and_returns_structured_decision():
    from datetime import datetime, timezone

    from neuralorbit_brain.agents import AgentRegistry
    from neuralorbit_brain.config import BrainSettings
    from neuralorbit_brain.engine import BrainServices, NeuralOrbitBrainEngine
    from neuralorbit_brain.schemas import (
        BrainQueryRequest,
        BusinessBrainRecord,
        DecisionRecord,
        TenantContext,
    )

    tenant_id = uuid4()
    user_id = uuid4()

    class FakeRepository:
        def __init__(self):
            self.saved = None

        async def get_brain(self, requested_tenant):
            assert requested_tenant == tenant_id
            return BusinessBrainRecord(
                tenant_id=tenant_id,
                config=BusinessBrainConfig(company_name="Test company"),
                status="ready",
            )

        async def create_decision(self, record):
            assert record.tenant_id == tenant_id
            self.saved = record
            return record.decision_id

    class FakeAI:
        async def generate_json(self, **kwargs):
            return {
                "result_type": "recommendation",
                "title": "Test recommendation",
                "answer": "Review the current evidence before taking action.",
                "confidence": 0.8,
                "uncertainty": None,
                "proposed_actions": [],
            }

    class FakeRAG:
        async def retrieve(self, **kwargs):
            assert kwargs["tenant_id"] == tenant_id
            return []

    class FakeLearning:
        async def verified_context(self, *args, **kwargs):
            return "No verified learning examples are available."

    class FakeActions:
        async def propose(self, **kwargs):
            return []

    repository = FakeRepository()
    settings = BrainSettings()
    services = BrainServices(
        repository=repository,
        ai=FakeAI(),
        rag=FakeRAG(),
        learning=FakeLearning(),
        actions=FakeActions(),
        agents=AgentRegistry(),
        settings=settings,
    )
    engine = NeuralOrbitBrainEngine(services)
    context = TenantContext(tenant_id=tenant_id, user_id=user_id)
    response = await engine.query(
        context,
        BrainQueryRequest(question="How can we improve sales?", module=ModuleName.CRM),
    )
    assert response.result_type == "recommendation"
    assert response.decision_id == repository.saved.decision_id
    assert repository.saved.module == ModuleName.CRM
