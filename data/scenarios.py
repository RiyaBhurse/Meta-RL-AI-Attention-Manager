"""
Realistic notification scenario generator.
Produces 30-50 notifications per episode with variety across
work, social, promotional, and urgent categories.
"""

import random
from dataclasses import dataclass, asdict
from typing import List, Optional


@dataclass
class Notification:
    app: str
    source_category: str  # work, social, promotional, urgent
    type: str  # urgent, social, promotional
    priority: float  # 0.0 - 1.0
    timestamp: int  # step number
    description: str


# Notification templates organized by category
TEMPLATES = {
    "urgent": [
        {"app": "Phone", "description": "Incoming call from Boss", "priority_range": (0.85, 1.0)},
        {"app": "SMS", "description": "Emergency alert from family", "priority_range": (0.9, 1.0)},
        {"app": "Slack", "description": "Production server down - oncall alert", "priority_range": (0.9, 1.0)},
        {"app": "Email", "description": "Urgent deadline reminder from manager", "priority_range": (0.8, 0.95)},
        {"app": "Calendar", "description": "Meeting starting in 2 minutes", "priority_range": (0.8, 0.95)},
        {"app": "SMS", "description": "Two-factor authentication code", "priority_range": (0.85, 1.0)},
        {"app": "Slack", "description": "Direct message from CEO", "priority_range": (0.85, 0.95)},
    ],
    "work": [
        {"app": "Email", "description": "New code review request", "priority_range": (0.5, 0.75)},
        {"app": "Slack", "description": "Team channel discussion update", "priority_range": (0.3, 0.6)},
        {"app": "Jira", "description": "Ticket assigned to you", "priority_range": (0.5, 0.7)},
        {"app": "GitHub", "description": "PR comment on your pull request", "priority_range": (0.4, 0.7)},
        {"app": "Email", "description": "Weekly team newsletter", "priority_range": (0.1, 0.3)},
        {"app": "Slack", "description": "Random channel meme posted", "priority_range": (0.05, 0.2)},
        {"app": "Calendar", "description": "Optional team social event reminder", "priority_range": (0.2, 0.4)},
        {"app": "Confluence", "description": "Document shared with you", "priority_range": (0.3, 0.5)},
    ],
    "social": [
        {"app": "WhatsApp", "description": "Friend sent a photo", "priority_range": (0.1, 0.4)},
        {"app": "Instagram", "description": "Someone liked your post", "priority_range": (0.05, 0.2)},
        {"app": "Twitter", "description": "New follower notification", "priority_range": (0.05, 0.15)},
        {"app": "WhatsApp", "description": "Group chat message", "priority_range": (0.1, 0.35)},
        {"app": "Facebook", "description": "Birthday reminder", "priority_range": (0.15, 0.3)},
        {"app": "Instagram", "description": "New story from close friend", "priority_range": (0.1, 0.3)},
        {"app": "WhatsApp", "description": "Message from partner", "priority_range": (0.4, 0.7)},
        {"app": "Discord", "description": "Gaming group voice chat active", "priority_range": (0.05, 0.25)},
    ],
    "promotional": [
        {"app": "Email", "description": "50% off sale at online store", "priority_range": (0.0, 0.1)},
        {"app": "App Store", "description": "App update available", "priority_range": (0.0, 0.1)},
        {"app": "Email", "description": "Newsletter from tech blog", "priority_range": (0.05, 0.2)},
        {"app": "Shopping", "description": "Your package has shipped", "priority_range": (0.2, 0.4)},
        {"app": "News", "description": "Breaking news alert", "priority_range": (0.1, 0.4)},
        {"app": "YouTube", "description": "New video from subscribed channel", "priority_range": (0.05, 0.2)},
        {"app": "Spotify", "description": "New playlist recommendation", "priority_range": (0.0, 0.1)},
        {"app": "Email", "description": "Subscription renewal reminder", "priority_range": (0.15, 0.3)},
    ],
}

# Map source_category to notification type
CATEGORY_TO_TYPE = {
    "urgent": "urgent",
    "work": "social",  # work notifications are not urgent but not promotional
    "social": "social",
    "promotional": "promotional",
}


def generate_notification(step: int, category: str, noise: float = 0.0) -> Notification:
    """Generate a single notification from a category with optional noise on priority."""
    templates = TEMPLATES[category]
    template = random.choice(templates)
    lo, hi = template["priority_range"]
    priority = random.uniform(lo, hi)

    # Add noise (for harder difficulty)
    if noise > 0:
        priority += random.uniform(-noise, noise)
        priority = max(0.0, min(1.0, priority))

    ntype = CATEGORY_TO_TYPE[category]
    # Override: urgent category always gets urgent type
    if category == "urgent":
        ntype = "urgent"

    return Notification(
        app=template["app"],
        source_category=category,
        type=ntype,
        priority=round(priority, 3),
        timestamp=step,
        description=template["description"],
    )


def generate_episode(
    num_notifications: int = 40,
    difficulty: str = "easy",
    seed: Optional[int] = None,
) -> List[Notification]:
    """
    Generate a full episode of notifications.

    Difficulty controls the distribution and noise:
    - easy: clear separation, mostly obvious choices
    - medium: mixed signals, moderate ambiguity
    - hard: noisy priorities, conflicting signals
    """
    if seed is not None:
        random.seed(seed)

    if difficulty == "easy":
        weights = {"urgent": 0.15, "work": 0.25, "social": 0.25, "promotional": 0.35}
        noise = 0.0
    elif difficulty == "medium":
        weights = {"urgent": 0.2, "work": 0.3, "social": 0.3, "promotional": 0.2}
        noise = 0.15
    else:  # hard
        weights = {"urgent": 0.25, "work": 0.3, "social": 0.25, "promotional": 0.2}
        noise = 0.3

    categories = list(weights.keys())
    probs = list(weights.values())

    notifications = []
    for step in range(num_notifications):
        category = random.choices(categories, weights=probs, k=1)[0]
        notif = generate_notification(step, category, noise=noise)
        notifications.append(notif)

    return notifications


def notification_to_dict(n: Notification) -> dict:
    return asdict(n)
