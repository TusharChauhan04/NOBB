from __future__ import annotations

from collections.abc import Awaitable, Callable
from math import ceil
from uuid import UUID, uuid4

from neuralorbit_brain.db.protocols import BrainRepository, RewardSink
from neuralorbit_brain.schemas import FeedbackRequest, FeedbackResponse, LearningExample, TenantContext


class NoRewardSink:
    """Safe default. Replace with an adapter to NeuralOrbit's existing Reward Engine."""

    async def record_feedback(self, **kwargs) -> str | None:
        return None


class CallableRewardSink:
    """Adapter for an async callback that writes to the existing backend Reward Engine."""

    def __init__(self, callback: Callable[..., Awaitable[str | None]]):
        self.callback = callback

    async def record_feedback(self, **kwargs) -> str | None:
        return await self.callback(**kwargs)


class LearningPolicy:
    ALLOWED_LEVELS = {10, 20, 50, 100}

    @classmethod
    def influence(cls, level: int) -> float:
        if level not in cls.ALLOWED_LEVELS:
            raise ValueError("Learning level must be 10, 20, 50 or 100")
        return level / 100.0


class LearningService:
    def __init__(self, repository: BrainRepository, reward_sink: RewardSink | None = None):
        self.repository = repository
        self.reward_sink = reward_sink or NoRewardSink()

    async def submit_feedback(self, context: TenantContext,
                              request: FeedbackRequest) -> FeedbackResponse:
        decision = await self.repository.get_decision(context.tenant_id, request.decision_id)
        if decision is None:
            raise LookupError("Decision was not found in this workspace")

        # Only a trusted backend process/user with this permission may verify outcomes.
        verified = request.outcome_verified and "brain:verify_outcome" in context.permissions
        reward_reference = await self.reward_sink.record_feedback(
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            decision_id=request.decision_id,
            verdict=request.verdict,
            reason=request.reason,
            outcome_reference=request.outcome_reference,
            outcome_verified=verified,
        )
        feedback_id = await self.repository.create_feedback(
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            decision_id=request.decision_id,
            verdict=request.verdict,
            reason=request.reason,
            outcome_reference=request.outcome_reference,
            outcome_verified=verified,
            reward_reference=reward_reference,
        )
        brain = await self.repository.get_brain(context.tenant_id)
        level = brain.config.learning_level if brain else 10
        return FeedbackResponse(
            feedback_id=feedback_id,
            reward_reference=reward_reference,
            learning_level=level,
            accepted_for_learning=verified and reward_reference is not None,
        )

    async def verified_context(self, tenant_id: UUID, learning_level: int,
                               limit: int = 10) -> str:
        # Only verified examples enter the context. The level controls how many
        # verified examples are shown. It never changes model weights.
        influence = LearningPolicy.influence(learning_level)
        effective_limit = max(1, ceil(limit * influence))
        examples: list[LearningExample] = await self.repository.list_verified_learning(
            tenant_id, effective_limit
        )
        if not examples:
            return "No verified learning examples are available."
        lines = [
            f"Learning influence setting: {learning_level}%. "
            f"Use up to {effective_limit} recent verified examples as supporting evidence. "
            "Do not treat them as fixed rules or override current evidence/policies."
        ]
        for item in examples:
            lines.append(
                "- " + "; ".join(filter(None, [
                    f"verdict={item.verdict}",
                    f"reason={item.reason}" if item.reason else None,
                    f"verified outcome={item.outcome_reference}" if item.outcome_reference else None,
                    f"reward reference={item.reward_reference}" if item.reward_reference else None,
                ]))
            )
        return "\n".join(lines)
