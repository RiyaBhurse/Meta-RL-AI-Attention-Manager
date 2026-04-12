"""
Typed Pydantic models for the AI Attention Manager OpenEnv environment.

Defines strongly-typed Observation, Action, and Reward models as required
by the OpenEnv specification.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# ─── Notification Model ──────────────────────────────────────────────────────

class NotificationModel(BaseModel):
    """A single notification in the stream."""
    app: str = Field(..., description="Source application (e.g., Slack, Email, WhatsApp)")
    source_category: str = Field(..., description="Category: urgent, work, social, promotional")
    type: str = Field(..., description="Notification type: urgent, social, promotional")
    priority: float = Field(..., ge=0.0, le=1.0, description="Priority score [0.0, 1.0]")
    timestamp: int = Field(..., ge=0, description="Step number when notification arrived")
    description: str = Field(..., description="Human-readable notification description")


# ─── Observation Model ───────────────────────────────────────────────────────

class Observation(BaseModel):
    """
    Full observation returned by the environment at each step.

    The agent sees the user's cognitive state (focus, stress), the current
    notification details, and a history of recent actions.
    """
    focus_level: float = Field(..., ge=0.0, le=100.0, description="Current cognitive focus [0-100]")
    stress_level: float = Field(..., ge=0.0, le=100.0, description="Current stress level [0-100]")
    time_step: int = Field(..., ge=0, description="Current step in the episode")
    total_steps: int = Field(..., ge=1, description="Total notifications in the episode")
    notification: Optional[NotificationModel] = Field(None, description="Current notification (None when episode is done)")
    action_history: List[str] = Field(default_factory=list, description="Last 5 actions taken (as names)")
    done: bool = Field(False, description="Whether the episode has ended")


# ─── Action Model ────────────────────────────────────────────────────────────

class Action(BaseModel):
    """
    Action taken by the agent.

    Discrete action space with 4 choices:
      0 = show_now  - Immediately display the notification
      1 = delay     - Hold for later delivery
      2 = batch     - Group with similar notifications
      3 = ignore    - Suppress entirely
    """
    action: int = Field(..., ge=0, le=3, description="Action ID: 0=show_now, 1=delay, 2=batch, 3=ignore")

    @property
    def name(self) -> str:
        return ["show_now", "delay", "batch", "ignore"][self.action]


# ─── Reward Model ────────────────────────────────────────────────────────────

class Reward(BaseModel):
    """
    Reward signal returned after each step.

    Multi-component continuous reward combining focus maintenance,
    stress penalty, decision quality, and interruption efficiency.
    """
    value: float = Field(..., description="Total step reward (continuous)")
    focus_component: float = Field(0.0, description="Reward from focus maintenance")
    stress_component: float = Field(0.0, description="Penalty from stress level")
    decision_component: float = Field(0.0, description="Bonus/penalty for action-notification match")


# ─── Info Model ──────────────────────────────────────────────────────────────

class StepInfo(BaseModel):
    """Additional info returned with each step."""
    action_name: str = Field(..., description="Name of the action taken")
    focus_delta: float = Field(..., description="Change in focus this step")
    stress_delta: float = Field(..., description="Change in stress this step")
    notification_handled: NotificationModel = Field(..., description="The notification that was handled")
    total_reward: float = Field(..., description="Cumulative reward so far")


# ─── Episode Result Model ────────────────────────────────────────────────────

class EpisodeResult(BaseModel):
    """Result of a completed episode."""
    task: str = Field(..., description="Task difficulty: easy, medium, hard")
    score: float = Field(..., gt=0.0, lt=1.0, description="Grader score (0.0, 1.0) exclusive")
    reward: float = Field(..., description="Total cumulative reward")
    steps: int = Field(..., ge=0, description="Number of steps taken")
    final_focus: float = Field(..., ge=0.0, le=100.0, description="Focus at episode end")
    final_stress: float = Field(..., ge=0.0, le=100.0, description="Stress at episode end")
