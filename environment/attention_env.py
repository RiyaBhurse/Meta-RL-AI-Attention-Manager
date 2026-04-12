"""
AttentionEnv: OpenEnv-compatible RL environment for smart notification management.

The agent receives a stream of notifications and must decide how to handle each one
(show_now, delay, batch, ignore) to maximize user focus and minimize stress.

Implements the full OpenEnv spec: step(), reset(), state() with typed Pydantic models.
"""

from typing import Any, List, Optional, Tuple

from data.scenarios import generate_episode, notification_to_dict, Notification
from environment.dynamics import (
    SHOW_NOW, DELAY, BATCH, IGNORE, ACTION_NAMES,
    compute_focus_delta, compute_stress_delta,
    natural_recovery, compute_reward, clamp,
)
from models import Observation, Action, Reward, StepInfo, NotificationModel


class AttentionEnv:
    """
    OpenEnv-compatible RL environment for attention management.

    Observation space (typed: models.Observation):
        - focus_level: float [0, 100]
        - stress_level: float [0, 100]
        - time_step: int
        - notification: NotificationModel with app, type, priority, description
        - action_history: list of last 5 actions

    Action space (typed: models.Action):
        0 = show_now
        1 = delay
        2 = batch
        3 = ignore

    The episode ends when all notifications have been processed.
    """

    NUM_ACTIONS = 4

    def __init__(
        self,
        num_notifications: int = 40,
        difficulty: str = "easy",
        seed: Optional[int] = None,
    ):
        self.num_notifications = num_notifications
        self.difficulty = difficulty
        self.seed = seed

        # State variables (initialized in reset)
        self.focus: float = 0.0
        self.stress: float = 0.0
        self.step_count: int = 0
        self.notifications: List[Notification] = []
        self.current_notification: Optional[Notification] = None
        self.action_history: List[int] = []
        self.total_reward: float = 0.0
        self.done: bool = True

    def reset(self) -> dict:
        """Initialize user state and notification stream. Returns initial observation."""
        self.notifications = generate_episode(
            num_notifications=self.num_notifications,
            difficulty=self.difficulty,
            seed=self.seed,
        )
        self.focus = 70.0  # Start with decent focus
        self.stress = 20.0  # Start with low stress
        self.step_count = 0
        self.action_history = []
        self.total_reward = 0.0
        self.done = False

        self.current_notification = self.notifications[0]
        return self._get_obs()

    def step(self, action: int) -> Tuple[dict, float, bool, dict]:
        """
        Apply action to current notification, advance environment.

        Args:
            action: int in {0, 1, 2, 3}

        Returns:
            (observation, reward, done, info)
        """
        if self.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        if action not in (SHOW_NOW, DELAY, BATCH, IGNORE):
            raise ValueError(f"Invalid action {action}. Must be 0-3.")

        notif = self.current_notification
        priority = notif.priority
        ntype = notif.type

        # Compute state changes
        focus_delta = compute_focus_delta(action, priority, self.focus)
        stress_delta = compute_stress_delta(action, priority, self.stress)

        # Apply natural recovery
        focus_recovery, stress_decay = natural_recovery(
            self.focus, self.stress, self.step_count
        )

        # Update state
        self.focus = clamp(self.focus + focus_delta + focus_recovery)
        self.stress = clamp(self.stress + stress_delta + stress_decay)

        # Compute reward
        reward = compute_reward(
            self.focus, self.stress,
            focus_delta, stress_delta,
            action, priority, ntype,
        )
        self.total_reward += reward

        # Record action
        self.action_history.append(action)

        # Advance to next notification
        self.step_count += 1
        if self.step_count >= len(self.notifications):
            self.done = True
            self.current_notification = None
        else:
            self.current_notification = self.notifications[self.step_count]

        info = {
            "action_name": ACTION_NAMES[action],
            "focus_delta": round(focus_delta, 2),
            "stress_delta": round(stress_delta, 2),
            "notification_handled": notification_to_dict(notif),
            "total_reward": round(self.total_reward, 4),
        }

        return self._get_obs(), reward, self.done, info

    def state(self) -> dict:
        """Return current environment state (OpenEnv spec)."""
        return self._get_obs()

    def _get_obs(self) -> dict:
        """Build observation dictionary."""
        notif_dict = None
        if self.current_notification is not None:
            notif_dict = notification_to_dict(self.current_notification)

        # Last 5 actions as action names
        recent_actions = [
            ACTION_NAMES[a] for a in self.action_history[-5:]
        ]

        return {
            "focus_level": round(self.focus, 2),
            "stress_level": round(self.stress, 2),
            "time_step": self.step_count,
            "total_steps": len(self.notifications),
            "notification": notif_dict,
            "action_history": recent_actions,
            "done": self.done,
        }

    def get_typed_observation(self) -> Observation:
        """Return current observation as a typed Pydantic model."""
        obs = self._get_obs()
        notif_model = None
        if obs["notification"] is not None:
            notif_model = NotificationModel(**obs["notification"])
        return Observation(
            focus_level=obs["focus_level"],
            stress_level=obs["stress_level"],
            time_step=obs["time_step"],
            total_steps=obs["total_steps"],
            notification=notif_model,
            action_history=obs["action_history"],
            done=obs["done"],
        )
