from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from neuralorbit_brain.db.protocols import (
    ActionAuthorizer,
    ActionExecutor,
    BrainRepository,
)
from neuralorbit_brain.schemas import ActionDraft, ActionProposalRecord, ModuleName, TenantContext


@dataclass(frozen=True)
class ActionDefinition:
    name: str
    module: ModuleName
    required_permission: str
    required_arguments: dict[str, type]
    optional_arguments: dict[str, type] | None = None
    risk_level: str = "low"
    max_risk: str = "low"

    def validate(self, arguments: dict[str, Any]) -> None:
        optional = self.optional_arguments or {}
        allowed = set(self.required_arguments) | set(optional)
        extra = set(arguments) - allowed
        missing = set(self.required_arguments) - set(arguments)
        if extra or missing:
            raise ValueError(f"Invalid action arguments. Missing={sorted(missing)}, extra={sorted(extra)}")
        for key, expected in {**self.required_arguments, **optional}.items():
            if key in arguments and (not isinstance(arguments[key], expected) or
                                     (expected is int and isinstance(arguments[key], bool))):
                raise ValueError(f"Invalid type for action argument: {key}")


class ActionRegistry:
    def __init__(self) -> None:
        self._items: dict[str, ActionDefinition] = {}

    def register(self, definition: ActionDefinition) -> None:
        if definition.name in self._items:
            raise ValueError(f"Action is already registered: {definition.name}")
        self._items[definition.name] = definition

    def get(self, name: str) -> ActionDefinition | None:
        return self._items.get(name)


class DisabledActionExecutor:
    enabled = False

    async def execute(self, **kwargs) -> dict[str, Any]:
        raise RuntimeError("No business action executor is connected")


class ActionGateway:
    """Creates proposals and gates approval/execution through backend permissions."""

    RISK_ORDER = {"low": 1, "medium": 2, "high": 3}

    def __init__(self, repository: BrainRepository, registry: ActionRegistry,
                 executor: ActionExecutor | None = None,
                 authorizer: ActionAuthorizer | None = None):
        self.repository = repository
        self.registry = registry
        self.executor = executor or DisabledActionExecutor()
        self.authorizer = authorizer

    async def propose(self, *, context: TenantContext, decision_id: UUID,
                      module: ModuleName, drafts: list[ActionDraft]) -> list[UUID]:
        created: list[UUID] = []
        for draft in drafts:
            definition = self.registry.get(draft.action_name)
            # Unknown tools are dropped. Model output can never create a new tool.
            if definition is None or definition.module != module:
                continue
            try:
                definition.validate(draft.arguments)
            except ValueError:
                continue
            if definition.risk_level not in self.RISK_ORDER or definition.max_risk not in self.RISK_ORDER:
                continue
            if self.RISK_ORDER[draft.risk] > self.RISK_ORDER[definition.max_risk]:
                continue
            if self.RISK_ORDER[definition.risk_level] > self.RISK_ORDER[definition.max_risk]:
                continue
            effective_risk = max(
                (draft.risk, definition.risk_level),
                key=lambda item: self.RISK_ORDER[item],
            )
            record = ActionProposalRecord(
                tenant_id=context.tenant_id,
                decision_id=decision_id,
                action_name=draft.action_name,
                arguments=draft.arguments,
                reason=draft.reason,
                risk=effective_risk,
                created_by=context.user_id,
            )
            created.append(await self.repository.create_action(record))
        return created

    async def approve(self, context: TenantContext, action_id: UUID) -> str:
        action = await self.repository.get_action(context.tenant_id, action_id)
        if action is None:
            raise LookupError("Action proposal was not found")
        definition = self.registry.get(action.action_name)
        if definition is None:
            raise PermissionError("Action is not registered")
        if "brain:approve_actions" not in context.permissions:
            raise PermissionError("You do not have permission to approve actions")
        await self._check_tool_permission(context, definition)
        changed = await self.repository.transition_action(
            context.tenant_id, action_id, "proposed", "approved", actor_id=context.user_id
        )
        if not changed:
            raise RuntimeError("Action is no longer in the proposed state")
        return "Action approved. It has not been executed."

    async def _check_tool_permission(self, context: TenantContext, definition: ActionDefinition) -> None:
        if definition.required_permission not in context.permissions:
            raise PermissionError(f"Missing required permission: {definition.required_permission}")
        if self.authorizer and not await self.authorizer.authorize(
            tenant_id=context.tenant_id, user_id=context.user_id,
            permission=definition.required_permission, module=definition.module.value,
        ):
            raise PermissionError("The backend denied this action")

    async def execute(self, context: TenantContext, action_id: UUID) -> dict[str, Any]:
        if getattr(self.executor, "enabled", True) is False:
            raise RuntimeError("Action execution is disabled until the backend connects an executor")
        if "brain:execute_actions" not in context.permissions:
            raise PermissionError("You do not have permission to execute actions")
        action = await self.repository.get_action(context.tenant_id, action_id)
        if action is None:
            raise LookupError("Action proposal was not found")
        if action.status != "approved":
            raise RuntimeError("Only an approved action can execute")
        definition = self.registry.get(action.action_name)
        if definition is None:
            raise PermissionError("Action is not registered")
        await self._check_tool_permission(context, definition)
        changed = await self.repository.transition_action(
            context.tenant_id, action_id, "approved", "executing"
        )
        if not changed:
            raise RuntimeError("Action was already processed")
        try:
            result = await self.executor.execute(
                tenant_id=context.tenant_id,
                user_id=context.user_id,
                action_name=action.action_name,
                arguments=action.arguments,
                idempotency_key=str(action.action_id),
            )
        except Exception as exc:
            await self.repository.transition_action(
                context.tenant_id, action_id, "executing", "failed",
                result={"error_type": type(exc).__name__},
            )
            raise
        await self.repository.transition_action(
            context.tenant_id, action_id, "executing", "executed", result=result
        )
        return result
