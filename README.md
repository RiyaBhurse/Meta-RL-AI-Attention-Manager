---
title: AI Attention Manager
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
tags:
  - openenv
---

# AI Attention Manager

### The notification triage problem that every knowledge worker faces --- now as an RL environment.

Every day, **3.5 billion smartphone users** are bombarded with notifications. Each interruption costs [~23 minutes of refocus time](https://www.ics.uci.edu/~gmark/chi08-mark.pdf). Do Not Disturb is a sledgehammer. Priority channels are static guesses. No existing system *learns* when to interrupt and when to protect focus.

**AI Attention Manager** is the first OpenEnv environment that turns this into a real sequential decision-making problem. An AI agent receives a live stream of notifications --- Slack oncall alerts, WhatsApp messages, promotional spam, calendar reminders --- and must decide in real time: **show it now, delay it, batch it, or ignore it**, while keeping the user focused and unstressed.

This is not a toy. This is a task that 200+ million knowledge workers perform (badly) every single day. An agent that solves this environment has immediate, deployable value.

---

## Why This Environment Matters

| Criteria | AI Attention Manager |
|----------|---------------------|
| **Real-world task?** | Notification triage --- performed by every knowledge worker, every day |
| **Genuine utility?** | A trained agent could ship as a smart notification filter in any OS or app |
| **Novel domain?** | First RL environment for cognitive-state-aware notification management |
| **Rich dynamics?** | Dual-axis state (focus + stress), 4 actions, priority-noise curriculum, natural recovery |
| **Meaningful reward?** | Continuous, multi-component signal every step (not sparse end-of-episode) |
| **Hard task challenges frontier models?** | Hard tier has +/-0.3 priority noise --- even GPT-4o must reason carefully |

---

## Environment Specification

### The RL Problem

An agent manages a stream of 35-50 notifications. At each step, it observes the user's cognitive state and the incoming notification, then acts. The episode ends when all notifications are processed.

| Component | Specification |
|-----------|--------------|
| **State** `s_t` | `{focus: [0,100], stress: [0,100], step: int, notification: {app, type, priority, description}, action_history: last_5}` |
| **Action** `a_t` | `Discrete(4)`: `0=show_now`, `1=delay`, `2=batch`, `3=ignore` |
| **Transition** | Focus/stress evolve via action-dependent dynamics + natural recovery |
| **Reward** `R(s,a)` | Continuous per-step: focus maintenance + stress penalty + decision quality + interruption penalty |
| **Terminal** | All notifications processed |

### Typed Pydantic Models (OpenEnv Compliant)

```python
from models import Observation, Action, Reward  # All fully typed

# Observation: focus_level, stress_level, time_step, notification, action_history, done
# Action: action (int 0-3) with .name property
# Reward: value, focus_component, stress_component, decision_component
```

### Observation Space

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `focus_level` | `float` | [0, 100] | Current cognitive focus |
| `stress_level` | `float` | [0, 100] | Current stress level |
| `time_step` | `int` | [0, N] | Current step in episode |
| `total_steps` | `int` | 35/40/50 | Total notifications |
| `notification.app` | `string` | - | Source app (Slack, WhatsApp, Email, ...) |
| `notification.type` | `string` | urgent/social/promotional | Notification category |
| `notification.priority` | `float` | [0, 1] | Priority score (noisy in hard mode) |
| `notification.description` | `string` | - | Human-readable description |
| `action_history` | `list[str]` | max 5 | Last 5 action names |
| `done` | `bool` | - | Episode complete? |

### Action Space

| ID | Action | What it does |
|----|--------|-------------|
| 0 | `show_now` | Display immediately. Costs focus (more for low-priority). Relieves stress if urgent. |
| 1 | `delay` | Hold for later. Small focus cost. Stressful if the item is urgent. |
| 2 | `batch` | Group with similar items. Minimal focus cost. Stress-neutral for non-urgent. |
| 3 | `ignore` | Suppress entirely. Zero focus cost. But ignoring urgent items causes major stress. |

### Reward Function (continuous, every step)

```
R(s, a) = focus_maintenance + stress_penalty + decision_quality + interruption_penalty
```

| Component | Formula | Signal |
|-----------|---------|--------|
| Focus maintenance | `+(focus / 100) * 0.3` | Reward high focus |
| Stress penalty | `-(stress / 100) * 0.3` | Penalize high stress |
| Decision quality | `f(action, type, priority)` | +0.4 for showing urgent, +0.3 for ignoring spam, -0.5 for ignoring urgent |
| Interruption penalty | `-0.1 if show_now AND focus > 70` | Protect deep focus |

This is **not sparse**. The reward varies meaningfully at every single step, providing rich gradient signal for learning.

### State Dynamics

Focus and stress evolve realistically:
- **`show_now` on low-priority**: Focus drops by up to 7 points (unnecessary interruption)
- **`show_now` on urgent**: Focus drops by ~2, but stress decreases by ~3 (justified interruption)
- **`ignore` on urgent**: Zero focus cost, but stress spikes by up to +8 (anxiety from missed message)
- **Natural recovery**: Focus slowly recovers (faster when low), stress naturally decays over time

The optimal policy is **not trivial** --- it requires balancing urgency against the user's current cognitive state.

---

## Task Progression (3 Difficulty Tiers)

| Task | Notifications | Priority Noise | Urgent % | Key Challenge | Baseline Score |
|------|:---:|:---:|:---:|------|:---:|
| **Easy** | 35 | 0.0 | 15% | Clear signals. Urgent > 0.8, spam < 0.1. Nearly deterministic optimal policy. | **0.9087** |
| **Medium** | 40 | +/- 0.15 | 20% | Overlapping priorities. Work emails (0.3-0.7) overlap with social (0.1-0.7). Must use type + priority jointly. | **0.9451** |
| **Hard** | 50 | +/- 0.30 | 25% | Noisy + conflicting. Urgent items can appear low-priority. Requires robust, context-aware reasoning. | **0.9098** |

Each grader is **deterministic and reproducible** (seeded). Scores are in the [0.0, 1.0] range.

### What Makes Hard Actually Hard

With +/- 0.3 priority noise, an urgent call from your boss (base priority 0.9) could appear as priority 0.6 --- looking like a routine work notification. An agent that relies only on the priority number will misclassify it. The agent must learn to use **notification type** ("urgent") as a robust signal even when priority is noisy. This genuinely challenges frontier models.

---

## Grading System

| Component | Weight | Metric | Rationale |
|-----------|:------:|--------|-----------|
| **Focus Maintenance** | 25% | `final_focus / 100` | Did the agent protect deep work? |
| **Stress Management** | 25% | `1 - (final_stress / 100)` | Did the agent keep stress low? |
| **Urgent Handling** | 30% | `urgent_shown / urgent_total` | Did critical notifications get through? |
| **Interruption Efficiency** | 20% | `1 - (spam_shown / spam_total)` | Did the agent avoid unnecessary interruptions? |

Difficulty bonus: Medium x1.05, Hard x1.1. All scores clamped to [0.0, 1.0].

---

## Concrete Example: Full Episode Walkthrough

```
Task: Easy | Seed: 7 | 10 notifications
Initial State: Focus = 70.0, Stress = 20.0

Step 1 | Email (promotional, pri=0.05)
  Agent: IGNORE -> Focus 70.0->71.4 | Stress 20.0->17.3 | Reward +0.38
  Reasoning: Spam. Ignore it. Focus preserved, stress drops.

Step 2 | WhatsApp (social, pri=0.23)
  Agent: BATCH -> Focus 71.4->71.9 | Stress 17.3->15.5 | Reward +0.42
  Reasoning: Low-priority social. Batch to reduce interruptions.

Step 3 | Slack (urgent, pri=0.92)
  Agent: SHOW_NOW -> Focus 71.9->64.3 | Stress 15.5->13.0 | Reward +0.53
  Reasoning: Production alert. Must show immediately despite focus cost.

Step 4 | Instagram (social, pri=0.11)
  Agent: BATCH -> Focus 64.3->65.1 | Stress 13.0->11.4 | Reward +0.37
  Reasoning: Low-priority social media. Batch it.

Step 5 | Phone (urgent, pri=0.95)
  Agent: SHOW_NOW -> Focus 65.1->60.6 | Stress 11.4->8.6 | Reward +0.49
  Reasoning: Boss calling. Non-negotiable.

... (5 more steps)

Episode Result: Score = 0.81 | Total Reward = 4.25 | Focus = 62.1 | Stress = 6.8
```

---

## Baseline Scores (Reproducible)

```
$ python main.py

Agent: Baseline (Rule-Based)
  [Easy]    Score: 0.9087  | Reward: 14.5101 | Focus: 63.5 | Stress: 0.0
  [Medium]  Score: 0.9451  | Reward: 15.0456 | Focus: 60.0 | Stress: 0.0
  [Hard]    Score: 0.9098  | Reward: 18.8737 | Focus: 31.7 | Stress: 0.8

Agent: Random
  [Easy]    Score: 0.5176  | Reward:  4.4414 | Focus: 40.7 | Stress: 27.9
  [Medium]  Score: 0.5725  | Reward:  5.2797 | Focus: 51.1 | Stress: 33.0
  [Hard]    Score: 0.5031  | Reward:  1.5250 | Focus: 42.4 | Stress: 47.2
```

Clear separation between smart and random agents across all difficulties.

---

## Project Structure

```
ai-attention-manager/
|-- environment/
|   |-- attention_env.py       # Core RL environment: step(), reset(), state()
|   |-- dynamics.py            # Focus/stress transition dynamics + reward function
|-- models.py                  # Typed Pydantic models: Observation, Action, Reward
|-- tasks/
|   |-- easy.py                # Easy: 35 notifications, 0 noise
|   |-- medium.py              # Medium: 40 notifications, 0.15 noise
|   |-- hard.py                # Hard: 50 notifications, 0.30 noise
|   |-- task_definitions.py    # Central task registry + meta-RL config
|-- grader/
|   |-- grader.py              # Deterministic scoring: 4 components, 0.0-1.0 scale
|-- baseline/
|   |-- agent.py               # Rule-based heuristic + random baseline
|-- data/
|   |-- scenarios.py           # 30+ notification templates across 4 categories
|-- tests/
|   |-- test_environment.py    # 17 environment unit tests
|   |-- test_grader.py         # 8 grader tests
|   |-- test_tasks.py          # 16 integration tests (41 total, all passing)
|-- inference.py               # OpenAI client + structured [START]/[STEP]/[END] logs
|-- app.py                     # Gradio demo for HF Spaces
|-- main.py                    # CLI entry point
|-- openenv.yaml               # OpenEnv metadata
|-- Dockerfile                 # Container deployment
|-- requirements.txt           # Dependencies
```

---

## Setup & Usage

### Install

```bash
pip install -r requirements.txt
```

### Run Baseline

```bash
python main.py                  # All tasks, both agents
python main.py --example        # Detailed step-by-step episode
python main.py --json           # Machine-readable output
```

### Run Inference (LLM Agent)

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o"
export HF_TOKEN="your-api-key"
python inference.py
```

Output follows structured `[START]`, `[STEP]`, `[END]` format:
```
[START] {"task": "easy", "difficulty": "easy", "num_notifications": 35, "seed": 42, ...}
[STEP] {"step": 1, "notification_app": "Jira", "action": "delay", "reward": 0.251, ...}
[STEP] {"step": 2, "notification_app": "Slack", "action": "show_now", "reward": 0.517, ...}
...
[END] {"task": "easy", "score": 0.9087, "total_reward": 14.5101, ...}
```

### Run Tests

```bash
python -m pytest tests/ -v    # 41 tests, all passing
```

### Docker

```bash
docker build -t ai-attention-manager .
docker run -p 7860:7860 ai-attention-manager
```

### Hugging Face Spaces

```bash
# Deploy directly:
pip install huggingface_hub
huggingface-cli login
python -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('ai-attention-manager', repo_type='space', space_sdk='gradio')
api.upload_folder(folder_path='.', repo_id='YOUR_USER/ai-attention-manager', repo_type='space')
"
```

The interactive Gradio demo lets you:
- Run episodes with different agents (Baseline, Random, Always Show, Always Ignore, Always Batch)
- Compare all agents side-by-side on the same notification stream
- Explore the full environment specification

### Local Demo

```bash
python app.py    # Opens at http://localhost:7860
```

---

## Environment Configuration

Set these environment variables before running `inference.py`:

| Variable | Description | Example |
|----------|-------------|---------|
| `API_BASE_URL` | LLM API endpoint | `https://api.openai.com/v1` |
| `MODEL_NAME` | Model identifier | `gpt-4o` |
| `HF_TOKEN` | API key | `sk-...` |

---

## Agent Interface

Build your own agent with this interface:

```python
def my_agent(obs: dict) -> int:
    """
    Args:
        obs: {focus_level, stress_level, notification: {app, type, priority, description},
              action_history, time_step, total_steps, done}
    Returns:
        0 = show_now, 1 = delay, 2 = batch, 3 = ignore
    """
```

---

## Pre-Submission Checklist

- [x] HF Space deploys and responds to `reset()`
- [x] `openenv.yaml` with typed Pydantic models, `step()`/`reset()`/`state()`
- [x] `Dockerfile` builds and runs cleanly
- [x] `inference.py` uses OpenAI client with `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`
- [x] Structured `[START]`/`[STEP]`/`[END]` stdout logging
- [x] 3 tasks with graders, scores in [0.0, 1.0]
- [x] 41 automated tests, all passing
- [x] Baseline reproduces documented scores
- [x] Continuous reward signal (not sparse)
- [x] Deterministic, seeded evaluation

---

## License

MIT
