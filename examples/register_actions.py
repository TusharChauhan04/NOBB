"""Example of registering a tool after its backend connector exists.

Registration permits a model to propose this exact action. It does not enable
execution. A separately reviewed ActionExecutor and backend permissions are still
required. Do not use example field names until they match the real CRM connector.
"""

from neuralorbit_brain.actions import ActionDefinition, ActionRegistry
from neuralorbit_brain.schemas import ModuleName


def make_action_registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(
        ActionDefinition(
            name="crm.create_followup_task",
            module=ModuleName.CRM,
            required_permission="crm:write",
            required_arguments={"lead_id": str, "due_date": str, "task_title": str},
            optional_arguments={"notes": str},
            max_risk="low",
        )
    )
    return registry
