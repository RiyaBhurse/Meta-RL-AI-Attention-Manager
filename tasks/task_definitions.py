"""
Central task registry with meta-RL configuration.

Defines all tasks, their parameters, difficulty progression, and meta-learning splits.
This module serves as the single source of truth for task configuration.
"""

from tasks.easy import EasyTask
from tasks.medium import MediumTask
from tasks.hard import HardTask


# ─── Task Difficulty Progression ─────────────────────────────────────────────

TASK_REGISTRY = {
    "easy": {
        "class": EasyTask,
        "difficulty": "easy",
        "num_notifications": 35,
        "description": (
            "Clear priority signals. Urgent items have priority > 0.8, "
            "spam/promotional < 0.1. Optimal policy is nearly deterministic."
        ),
        "notification_distribution": {
            "urgent": 0.15, "work": 0.25, "social": 0.25, "promotional": 0.35,
        },
        "priority_noise": 0.0,
        "success_criteria": {
            "target_score": 0.85,
            "min_urgent_handled": 0.90,
            "max_unnecessary_interruptions": 0.10,
        },
    },
    "medium": {
        "class": MediumTask,
        "difficulty": "medium",
        "num_notifications": 40,
        "description": (
            "Mixed signals with moderate ambiguity. Work and social notifications "
            "have overlapping priority ranges (0.3-0.7). Agent must use both type "
            "and priority to make good decisions."
        ),
        "notification_distribution": {
            "urgent": 0.20, "work": 0.30, "social": 0.30, "promotional": 0.20,
        },
        "priority_noise": 0.15,
        "success_criteria": {
            "target_score": 0.78,
            "min_urgent_handled": 0.85,
            "max_unnecessary_interruptions": 0.15,
        },
    },
    "hard": {
        "class": HardTask,
        "difficulty": "hard",
        "num_notifications": 50,
        "description": (
            "Noisy priority signals (+/- 0.3 noise) with conflicting cues. "
            "Urgent items can appear low-priority and vice versa. "
            "Requires a robust, context-aware policy."
        ),
        "notification_distribution": {
            "urgent": 0.25, "work": 0.30, "social": 0.25, "promotional": 0.20,
        },
        "priority_noise": 0.30,
        "success_criteria": {
            "target_score": 0.70,
            "min_urgent_handled": 0.75,
            "max_unnecessary_interruptions": 0.20,
        },
    },
}

# ─── Meta-RL Configuration ──────────────────────────────────────────────────

META_RL_CONFIG = {
    "meta_training": {
        "tasks": ["easy", "medium"],
        "seeds": list(range(100)),
        "description": (
            "Meta-training uses Easy and Medium tiers across 100 seeds each, "
            "providing 200 diverse training episodes. The agent should learn an "
            "adaptation strategy, not memorize specific notification streams."
        ),
    },
    "meta_testing": {
        "tasks": ["hard"],
        "seeds": list(range(100, 150)),
        "description": (
            "Meta-testing uses Hard tier with 50 held-out seeds. Evaluates "
            "whether the agent can adapt its policy to noisy, high-volume "
            "notification streams without additional training."
        ),
    },
    "meta_objective": (
        "Learn a policy adaptation strategy that, given a few steps of "
        "interaction with a new notification distribution, quickly identifies "
        "the noise level and category mix to maximize the grading score."
    ),
    "task_distribution_strategy": (
        "Each seed generates a unique notification stream with different "
        "category ordering and priority sampling. Across seeds within a "
        "difficulty tier, the marginal distribution is fixed but the "
        "realization varies. Across tiers, both the distribution and noise "
        "level change, requiring genuine adaptation."
    ),
}


# ─── Helper Functions ────────────────────────────────────────────────────────

def get_task(difficulty: str, seed: int = None):
    """Instantiate a task by difficulty name."""
    if difficulty not in TASK_REGISTRY:
        raise ValueError(f"Unknown difficulty '{difficulty}'. Choose from: {list(TASK_REGISTRY.keys())}")
    entry = TASK_REGISTRY[difficulty]
    kwargs = {"seed": seed} if seed is not None else {}
    return entry["class"](**kwargs)


def get_meta_train_tasks():
    """Return list of (task, seed) for meta-training."""
    config = META_RL_CONFIG["meta_training"]
    tasks = []
    for difficulty in config["tasks"]:
        for seed in config["seeds"]:
            tasks.append(get_task(difficulty, seed=seed))
    return tasks


def get_meta_test_tasks():
    """Return list of tasks for meta-testing."""
    config = META_RL_CONFIG["meta_testing"]
    tasks = []
    for difficulty in config["tasks"]:
        for seed in config["seeds"]:
            tasks.append(get_task(difficulty, seed=seed))
    return tasks


def list_tasks():
    """Print summary of all registered tasks."""
    for name, entry in TASK_REGISTRY.items():
        sc = entry["success_criteria"]
        print(f"  [{name.upper()}] {entry['num_notifications']} notifications, "
              f"noise={entry['priority_noise']}, target={sc['target_score']}")
        print(f"    {entry['description']}")
        print()
