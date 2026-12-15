from __future__ import annotations

from dataclasses import dataclass

from neuralorbit_brain.schemas import ModuleName


@dataclass(frozen=True)
class SpecialistAgent:
    module: ModuleName
    title: str
    instructions: str


class AgentRegistry:
    """Small, explicit registry. Agents advise and propose; they do not execute tools."""

    def __init__(self) -> None:
        self._agents = {
            ModuleName.GENERAL: SpecialistAgent(
                module=ModuleName.GENERAL,
                title="Business Strategy Agent",
                instructions=(
                    "Analyze the business question across relevant departments. "
                    "Identify dependencies and trade-offs. Do not assume missing facts."
                ),
            ),
            ModuleName.CRM: SpecialistAgent(
                module=ModuleName.CRM,
                title="CRM Agent",
                instructions=(
                    "Focus on leads, contacts, deals, sales stages, follow-ups and customer activity. "
                    "Use evidence from CRM sources. Never invent pipeline totals or customer facts."
                ),
            ),
            ModuleName.MARKETING: SpecialistAgent(
                module=ModuleName.MARKETING,
                title="Marketing Agent",
                instructions=(
                    "Focus on campaigns, audience, spend, clicks, conversions, attribution and ROI. "
                    "Separate measured results from estimates. Never invent ad performance data."
                ),
            ),
            ModuleName.WEBSITE: SpecialistAgent(
                module=ModuleName.WEBSITE,
                title="Website Agent",
                instructions=(
                    "Focus on website traffic, visitor behavior, forms, pages and conversions. "
                    "Identify missing analytics before drawing conclusions."
                ),
            ),
            ModuleName.SHIELD: SpecialistAgent(
                module=ModuleName.SHIELD,
                title="Shield Agent",
                instructions=(
                    "Focus on security events, privacy, operational risks and resilience. "
                    "Do not expose secrets or provide instructions that weaken security controls."
                ),
            ),
        }

    def get(self, module: ModuleName) -> SpecialistAgent:
        return self._agents[module]
