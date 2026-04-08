"""
Environment dynamics: how actions affect focus, stress, and productivity.

This module encodes the realistic cause-and-effect relationships between
notification handling decisions and the user's cognitive state.
"""

import math

# Action constants
SHOW_NOW = 0
DELAY = 1
BATCH = 2
IGNORE = 3

ACTION_NAMES = ["show_now", "delay", "batch", "ignore"]


def compute_focus_delta(action: int, priority: float, current_focus: float) -> float:
    """
    Compute change in focus level based on action and notification priority.

    Key dynamics:
    - Showing low-priority notifications interrupts focus significantly
    - Showing high-priority notifications has mild focus cost (justified interruption)
    - Batching preserves focus well
    - Ignoring preserves focus but only if notification is truly low-priority
    - Delaying has moderate focus preservation
    """
    if action == SHOW_NOW:
        # Interruption cost scales inversely with priority
        # High priority = small focus hit, low priority = big focus hit
        interruption_cost = (1.0 - priority) * 6.0 + 1.0
        return -interruption_cost

    elif action == DELAY:
        # Small focus cost from mental note-taking
        return -0.8

    elif action == BATCH:
        # Minimal focus cost - good for non-urgent items
        return -0.3

    elif action == IGNORE:
        # No focus cost from the notification itself
        # But ignoring high-priority creates anxiety (handled in stress)
        return 0.0

    return 0.0


def compute_stress_delta(action: int, priority: float, current_stress: float) -> float:
    """
    Compute change in stress level based on action and notification priority.

    Key dynamics:
    - Ignoring urgent notifications builds stress (fear of missing out / consequences)
    - Showing urgent notifications relieves potential stress
    - Constant interruptions from low-priority items add cumulative stress
    - Batching is generally stress-neutral
    """
    if action == SHOW_NOW:
        if priority >= 0.7:
            # Handling urgent items reduces stress
            return -3.0 * priority
        else:
            # Constant low-priority interruptions add stress
            return 2.0 * (1.0 - priority)

    elif action == DELAY:
        if priority >= 0.7:
            # Delaying urgent items causes mild stress
            return 4.0 * priority
        else:
            # Delaying non-urgent is fine
            return -0.5

    elif action == BATCH:
        if priority >= 0.8:
            # Batching very urgent items is stressful
            return 5.0 * priority
        else:
            # Batching normal items reduces stress from fewer interruptions
            return -1.0

    elif action == IGNORE:
        if priority >= 0.6:
            # Ignoring important items causes significant stress
            return 8.0 * priority
        else:
            # Ignoring spam/low-priority is stress-relieving
            return -1.5

    return 0.0


def natural_recovery(focus: float, stress: float, step: int):
    """
    Apply natural drift: focus tends to recover slowly, stress decays over time.
    This simulates the human tendency to regain concentration and calm down.
    """
    # Focus recovery: stronger when focus is low
    focus_recovery = 1.5 * (1.0 - focus / 100.0)

    # Stress decay: mild natural calming
    stress_decay = -0.5 * (stress / 100.0)

    return focus_recovery, stress_decay


def compute_reward(
    focus: float,
    stress: float,
    focus_delta: float,
    stress_delta: float,
    action: int,
    priority: float,
    notification_type: str,
) -> float:
    """
    Compute the step reward. Continuous and reflects long-term behavior.

    Components:
    1. Focus maintenance reward: higher focus = more reward
    2. Stress penalty: higher stress = more penalty
    3. Decision quality bonus: correct action for the notification type
    4. Interruption penalty: unnecessary interruptions
    """
    # Base reward from current state (normalized to [-1, 1] range)
    focus_reward = (focus / 100.0) * 0.3
    stress_penalty = -(stress / 100.0) * 0.3

    # Decision quality
    decision_bonus = 0.0

    if notification_type == "urgent":
        if action == SHOW_NOW:
            decision_bonus = 0.4 * priority
        elif action == DELAY:
            decision_bonus = -0.1
        elif action == BATCH:
            decision_bonus = -0.2 * priority
        elif action == IGNORE:
            decision_bonus = -0.5 * priority

    elif notification_type == "promotional":
        if action == SHOW_NOW:
            decision_bonus = -0.2
        elif action == IGNORE:
            decision_bonus = 0.3
        elif action == BATCH:
            decision_bonus = 0.2

    elif notification_type == "social":
        if priority < 0.3:
            # Low-priority social
            if action in (BATCH, IGNORE):
                decision_bonus = 0.2
            elif action == SHOW_NOW:
                decision_bonus = -0.15
        else:
            # Higher-priority social (e.g., partner message)
            if action == SHOW_NOW:
                decision_bonus = 0.15
            elif action == DELAY:
                decision_bonus = 0.1
            elif action == IGNORE:
                decision_bonus = -0.2 * priority

    # Interruption penalty: showing things when focus is high is costly
    if action == SHOW_NOW and focus > 70:
        decision_bonus -= 0.1

    reward = focus_reward + stress_penalty + decision_bonus
    return round(reward, 4)


def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))
