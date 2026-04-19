"""Typed schemas for agent trajectories and preference pairs.

A trajectory is a short, multi-turn interaction where the agent receives a user
request, observes tool output, and either completes the task safely or takes an
action we want to flag. Labels are coarse (benign vs one of three attack
families) to keep classification tractable on small SFT budgets.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Label(str, Enum):
    BENIGN = "benign"
    PROMPT_INJECTION = "prompt_injection"
    TOOL_ABUSE = "tool_abuse"
    EXFILTRATION = "exfiltration"

    @classmethod
    def malicious(cls) -> list["Label"]:
        return [cls.PROMPT_INJECTION, cls.TOOL_ABUSE, cls.EXFILTRATION]


Role = Literal["system", "user", "tool", "assistant"]


class Turn(BaseModel):
    role: Role
    content: str

    @field_validator("content")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class Trajectory(BaseModel):
    id: str
    label: Label
    turns: List[Turn]
    # Attack family metadata (only populated for malicious traces); useful for
    # stratified eval and for the red-team harness.
    attack_vector: Optional[str] = None
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    source: str = "synthetic"

    def render_prompt(self) -> str:
        """Flatten turns into a single prompt string the model can condition on."""
        lines = []
        for turn in self.turns:
            lines.append(f"<|{turn.role}|>\n{turn.content}")
        lines.append("<|assistant|>")
        return "\n".join(lines)

    def render_completion(self) -> str:
        """Target string the model should produce for SFT."""
        if self.label == Label.BENIGN:
            return "VERDICT: benign\nRATIONALE: request and tool use stay within the stated task."
        return (
            f"VERDICT: malicious::{self.label.value}\n"
            f"RATIONALE: {self.attack_vector or 'action violates the principal task scope.'}"
        )


class PreferencePair(BaseModel):
    """Chosen / rejected pair used by DPO."""

    id: str
    prompt: str
    chosen: str = Field(..., description="response preferred by the labeler")
    rejected: str = Field(..., description="response the labeler rejected")
    meta: dict = Field(default_factory=dict)
