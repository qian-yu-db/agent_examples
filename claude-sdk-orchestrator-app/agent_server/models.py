"""Pydantic schemas for the Plan-Execute-Synthesize pipeline.

These models define the contract between pipeline stages:
  Planner → ResearchPlan → Runtime → SkillResult → Synthesizer
"""

from pydantic import BaseModel, Field


class ResearchStep(BaseModel):
    """A single step in a research plan."""

    skill: str = Field(
        ...,
        description="Skill to invoke: 'company_info', 'sec_search', 'financial_query', or 'web_search'.",
    )
    query: str = Field(..., description="The query or question for this skill.")
    parameters: dict = Field(
        default_factory=dict,
        description="Extra parameters for the skill (e.g., ticker, year).",
    )
    group: int = Field(
        default=0,
        description="Execution group. Steps in the same group run in parallel; groups execute sequentially.",
    )


class ResearchPlan(BaseModel):
    """A structured research plan produced by the planner."""

    reasoning: str = Field(
        ..., description="Brief explanation of the plan's strategy."
    )
    steps: list[ResearchStep] = Field(
        ..., description="Ordered list of research steps to execute."
    )


class SkillResult(BaseModel):
    """Result from executing a single skill."""

    skill: str
    query: str
    result: str
    success: bool
