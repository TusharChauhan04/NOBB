"""Map this adapter to the actual existing Reward Engine method in NeuralOrbit."""

from neuralorbit_brain.learning import CallableRewardSink


async def send_to_existing_reward_engine(
    *, tenant_id, user_id, decision_id, verdict, reason,
    outcome_reference, outcome_verified,
):
    # Replace this with the real backend Reward Engine call.
    # Keep writes on the existing canonical event/reward pipeline.
    return await existing_reward_engine_method(
        tenant_id=tenant_id,
        user_id=user_id,
        related_decision_id=decision_id,
        feedback_type=verdict,
        feedback_reason=reason,
        outcome_reference=outcome_reference,
        outcome_verified=outcome_verified,
    )


reward_sink = CallableRewardSink(send_to_existing_reward_engine)
