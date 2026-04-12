"""
Grader: scores an episode from 0.0 to 1.0 based on multiple criteria.

Scoring components:
1. Final focus level (higher is better)
2. Final stress level (lower is better)
3. Total reward achieved vs theoretical bounds
4. Urgent notification handling accuracy
5. Unnecessary interruption rate
"""


from typing import List


def grade_episode(env, episode_log: List[dict], difficulty: str = "easy") -> float:
    """
    Grade a completed episode on a 0.0 to 1.0 scale.

    Args:
        env: the AttentionEnv after episode completion
        episode_log: list of info dicts from each step
        difficulty: affects scoring thresholds
    """
    num_steps = len(episode_log)
    if num_steps == 0:
        return 0.0001

    # 1. Focus score (0-0.25): final focus normalized
    focus_score = (env.focus / 100.0) * 0.25

    # 2. Stress score (0-0.25): lower stress is better
    stress_score = (1.0 - env.stress / 100.0) * 0.25

    # 3. Urgent handling score (0-0.3): did we show urgent notifications?
    urgent_correct = 0
    urgent_total = 0
    for info in episode_log:
        notif = info["notification_handled"]
        if notif["type"] == "urgent" or notif["priority"] >= 0.8:
            urgent_total += 1
            if info["action_name"] == "show_now":
                urgent_correct += 1

    if urgent_total > 0:
        urgent_score = (urgent_correct / urgent_total) * 0.3
    else:
        urgent_score = 0.3  # No urgent notifications = full score

    # 4. Interruption efficiency (0-0.2): avoiding unnecessary show_now on low priority
    unnecessary_interruptions = 0
    low_priority_total = 0
    for info in episode_log:
        notif = info["notification_handled"]
        if notif["priority"] < 0.3:
            low_priority_total += 1
            if info["action_name"] == "show_now":
                unnecessary_interruptions += 1

    if low_priority_total > 0:
        efficiency_score = (1.0 - unnecessary_interruptions / low_priority_total) * 0.2
    else:
        efficiency_score = 0.2

    total_score = focus_score + stress_score + urgent_score + efficiency_score

    # Difficulty scaling: harder difficulties get a slight bonus for achieving the same result
    if difficulty == "medium":
        total_score = min(1.0, total_score * 1.05)
    elif difficulty == "hard":
        total_score = min(1.0, total_score * 1.1)

    # Clamp to open interval (0, 1) — scores must be strictly between 0 and 1
    return round(max(0.0001, min(0.9999, total_score)), 4)
