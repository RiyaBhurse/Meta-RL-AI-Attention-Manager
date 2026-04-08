"""
Baseline agents for the Attention Management environment.

Provides a rule-based heuristic agent and a random agent for comparison.
"""

import random

# Action constants
SHOW_NOW = 0
DELAY = 1
BATCH = 2
IGNORE = 3


def baseline_agent(obs: dict) -> int:
    """
    Rule-based heuristic agent.

    Policy:
    - Urgent / high priority (>= 0.7) → show_now
    - Medium priority (0.3-0.7) → delay if focus is high, show if focus is low
    - Low priority (< 0.3) → batch promotional, ignore social spam
    """
    notif = obs.get("notification")
    if notif is None:
        return IGNORE

    priority = notif["priority"]
    ntype = notif["type"]
    focus = obs["focus_level"]

    # High priority: always show
    if priority >= 0.7 or ntype == "urgent":
        return SHOW_NOW

    # Medium priority
    if priority >= 0.3:
        if focus > 60:
            return DELAY  # Don't interrupt deep focus
        else:
            return SHOW_NOW  # Focus is already low, might as well show

    # Low priority
    if ntype == "promotional":
        return IGNORE
    else:
        return BATCH


def random_agent(obs: dict) -> int:
    """Random agent: picks a uniformly random action. Used as a lower baseline."""
    return random.randint(0, 3)
