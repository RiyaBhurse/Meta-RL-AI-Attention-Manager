"""
Inference script for AI Attention Manager.

Uses the OpenAI API client to run an LLM agent against the environment.
Reads credentials from environment variables:
  - API_BASE_URL: The API endpoint for the LLM
  - MODEL_NAME: The model identifier to use
  - HF_TOKEN: API key

Emits structured stdout logs in [START], [STEP], [END] format.

Usage:
    export API_BASE_URL="https://api.openai.com/v1"
    export MODEL_NAME="gpt-4o"
    export HF_TOKEN="your-api-key"
    python inference.py
"""

import os
import sys
import json
import time
from typing import Optional

from openai import OpenAI

from environment.attention_env import AttentionEnv
from environment.dynamics import ACTION_NAMES
from grader.grader import grade_episode


# ─── Configuration ───────────────────────────────────────────────────────────

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o")
HF_TOKEN = os.getenv("HF_TOKEN")

TASK_CONFIGS = {
    "easy":   {"num_notifications": 35, "difficulty": "easy",   "seed": 42},
    "medium": {"num_notifications": 40, "difficulty": "medium", "seed": 123},
    "hard":   {"num_notifications": 50, "difficulty": "hard",   "seed": 999},
}

SYSTEM_PROMPT = """You are an AI attention management agent. You manage a stream of digital notifications for a knowledge worker. Your goal is to maximize the user's focus and minimize their stress.

At each step, you observe:
- focus_level (0-100): The user's current cognitive focus
- stress_level (0-100): The user's current stress level
- notification: Details about the incoming notification (app, type, priority, description)
- action_history: Your last 5 actions

You must choose exactly ONE action (respond with just the number):
  0 = show_now  (immediately display - costs focus, but relieves stress if urgent)
  1 = delay     (hold for later - small focus cost, stressful if urgent)
  2 = batch     (group with similar - minimal focus cost, stress-neutral)
  3 = ignore    (suppress entirely - no focus cost, but very stressful if urgent)

STRATEGY GUIDELINES:
- Urgent/high-priority (>0.7): ALWAYS show_now (action 0) - missing urgent items causes massive stress
- Medium priority (0.3-0.7): delay (action 1) if focus > 60, show_now if focus is low
- Low priority promotional: ignore (action 3) to preserve focus
- Low priority social: batch (action 2) to reduce interruptions
- When focus is very high (>70), avoid show_now on non-urgent items

Respond with ONLY a single digit: 0, 1, 2, or 3."""


# ─── LLM Agent ───────────────────────────────────────────────────────────────

def create_client() -> OpenAI:
    """Create OpenAI client with environment-configured credentials."""
    return OpenAI(
        base_url=API_BASE_URL,
        api_key=HF_TOKEN,
    )


def llm_agent(client: OpenAI, obs: dict) -> int:
    """
    Use the LLM to select an action given the current observation.

    Args:
        client: OpenAI client instance
        obs: environment observation dict

    Returns:
        action: int in {0, 1, 2, 3}
    """
    notif = obs.get("notification")
    if notif is None:
        return 3  # ignore if no notification

    user_message = f"""Current State:
- Focus: {obs['focus_level']}/100
- Stress: {obs['stress_level']}/100
- Step: {obs['time_step']}/{obs['total_steps']}
- Recent actions: {obs['action_history']}

Incoming Notification:
- App: {notif['app']}
- Type: {notif['type']}
- Priority: {notif['priority']}
- Description: {notif['description']}

What action do you take? (0=show_now, 1=delay, 2=batch, 3=ignore)"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=5,
            temperature=0.0,
        )

        text = response.choices[0].message.content.strip()
        # Extract the first digit found
        for char in text:
            if char in "0123":
                return int(char)
        # Fallback: if no valid digit, use heuristic
        return _fallback_action(obs)

    except Exception as e:
        print(f"[WARN] LLM call failed: {e}, using fallback", file=sys.stderr)
        return _fallback_action(obs)


def _fallback_action(obs: dict) -> int:
    """Rule-based fallback when LLM is unavailable."""
    notif = obs.get("notification")
    if notif is None:
        return 3
    priority = notif["priority"]
    ntype = notif["type"]
    focus = obs["focus_level"]

    if priority >= 0.7 or ntype == "urgent":
        return 0  # show_now
    if priority >= 0.3:
        return 1 if focus > 60 else 0
    if ntype == "promotional":
        return 3  # ignore
    return 2  # batch


# ─── Episode Runner with Structured Logging ──────────────────────────────────

def run_task(client: OpenAI, task_name: str, config: dict) -> dict:
    """
    Run a single task with structured [START], [STEP], [END] logging.
    """
    env = AttentionEnv(
        num_notifications=config["num_notifications"],
        difficulty=config["difficulty"],
        seed=config["seed"],
    )

    obs = env.reset()
    episode_log = []

    # [START] log
    start_log = {
        "task": task_name,
        "difficulty": config["difficulty"],
        "num_notifications": config["num_notifications"],
        "seed": config["seed"],
        "initial_focus": obs["focus_level"],
        "initial_stress": obs["stress_level"],
    }
    print(f"[START] {json.dumps(start_log)}")

    step_num = 0
    while not obs["done"]:
        notif = obs["notification"]

        # Get action from LLM
        action = llm_agent(client, obs)

        prev_focus = obs["focus_level"]
        prev_stress = obs["stress_level"]

        obs, reward, done, info = env.step(action)
        episode_log.append(info)
        step_num += 1

        # [STEP] log
        step_log = {
            "step": step_num,
            "notification_app": notif["app"],
            "notification_type": notif["type"],
            "notification_priority": notif["priority"],
            "action": info["action_name"],
            "action_id": action,
            "reward": round(reward, 4),
            "cumulative_reward": round(env.total_reward, 4),
            "focus": obs["focus_level"],
            "stress": obs["stress_level"],
        }
        print(f"[STEP] {json.dumps(step_log)}")

    # Grade
    score = grade_episode(env, episode_log, difficulty=config["difficulty"])

    # [END] log
    end_log = {
        "task": task_name,
        "difficulty": config["difficulty"],
        "score": round(score, 4),
        "total_reward": round(env.total_reward, 4),
        "final_focus": round(env.focus, 2),
        "final_stress": round(env.stress, 2),
        "steps": len(episode_log),
    }
    print(f"[END] {json.dumps(end_log)}")

    return end_log


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    """Run inference on all 3 tasks with structured logging."""
    print(f"[INFO] API_BASE_URL={API_BASE_URL}", file=sys.stderr)
    print(f"[INFO] MODEL_NAME={MODEL_NAME}", file=sys.stderr)
    print(f"[INFO] HF_TOKEN={'***' + HF_TOKEN[-4:] if len(HF_TOKEN) > 4 else '(not set)'}", file=sys.stderr)

    client = create_client()

    all_results = []
    for task_name, config in TASK_CONFIGS.items():
        result = run_task(client, task_name, config)
        all_results.append(result)

    # Summary
    print("\n" + "=" * 60, file=sys.stderr)
    print("  INFERENCE RESULTS SUMMARY", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    for r in all_results:
        print(f"  [{r['task'].upper():6s}] score={r['score']:.4f}  "
              f"reward={r['total_reward']:.4f}  "
              f"focus={r['final_focus']:.1f}  "
              f"stress={r['final_stress']:.1f}", file=sys.stderr)
    print(file=sys.stderr)


if __name__ == "__main__":
    main()
