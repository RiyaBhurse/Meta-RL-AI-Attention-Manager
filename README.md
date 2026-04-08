# AI Attention Manager - Smart Notification Control using RL

A reinforcement learning environment where an agent learns to manage incoming digital notifications to **maximize user focus** and **minimize stress**.

## Problem Motivation

Modern digital life bombards us with notifications — work emails, social media pings, promotional spam, and genuinely urgent messages. The constant stream of interruptions fragments attention, reduces productivity, and increases stress. Most notification systems use simple rules (Do Not Disturb, priority channels), but they lack the ability to **learn** from context.

This project frames notification management as an RL problem: an agent observes the user's cognitive state and the incoming notification, then decides the optimal action to preserve focus while ensuring important messages get through.

## How RL Is Used

The environment implements the classic RL loop:

```
State → Action → Reward → Next State
```

- **State**: The agent observes the user's focus level, stress level, the current notification details (app, type, priority), and recent action history.
- **Action**: The agent chooses one of 4 actions: `show_now`, `delay`, `batch`, or `ignore`.
- **Reward**: A continuous signal reflecting focus maintenance, stress management, decision quality for the notification type, and interruption efficiency.
- **Transition**: Focus and stress evolve based on the action, notification priority, and natural recovery dynamics.

Over an episode (30-50 notifications), the agent must learn a policy that balances responsiveness to urgent items against protecting deep focus from unnecessary interruptions.

## State / Action / Reward Design

### Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `focus_level` | float [0-100] | Current user focus |
| `stress_level` | float [0-100] | Current user stress |
| `time_step` | int | Current step in episode |
| `notification.app` | string | Source app (WhatsApp, Slack, etc.) |
| `notification.type` | string | urgent / social / promotional |
| `notification.priority` | float [0-1] | Priority score |
| `action_history` | list[str] | Last 5 actions taken |

### Action Space

| Action | ID | Effect |
|--------|----|--------|
| `show_now` | 0 | Immediately display notification |
| `delay` | 1 | Hold for later delivery |
| `batch` | 2 | Group with similar notifications |
| `ignore` | 3 | Suppress entirely |

### Reward Components

- **Focus maintenance** (+): Higher focus → positive reward
- **Stress penalty** (−): Higher stress → negative reward
- **Decision quality** (+/−): Matching action to notification urgency
- **Interruption penalty** (−): Showing low-priority items during deep focus

## Example Episode

```
Initial State: Focus=70.0, Stress=20.0

Step  1 | Email        | promotional  | pri=0.05 | action=ignore   | reward=+0.38 | focus= 70.4 | stress= 17.8
Step  2 | WhatsApp     | social       | pri=0.23 | action=batch    | reward=+0.42 | focus= 70.2 | stress= 16.2
Step  3 | Slack        | urgent       | pri=0.92 | action=show_now | reward=+0.66 | focus= 61.5 | stress= 13.8
Step  4 | Instagram    | social       | pri=0.11 | action=batch    | reward=+0.37 | focus= 61.7 | stress= 12.8
Step  5 | Email        | promotional  | pri=0.02 | action=ignore   | reward=+0.39 | focus= 62.1 | stress= 11.0
...

Episode complete. Total reward: 4.2531
```

The agent learns that ignoring spam preserves focus, showing urgent messages prevents stress buildup, and batching social notifications reduces interruptions.

## Task Difficulties

| Level | Notifications | Description |
|-------|--------------|-------------|
| Easy | 35 | Clear priority signals, obvious urgent vs spam |
| Medium | 40 | Mixed signals, overlapping priority ranges |
| Hard | 50 | Noisy priorities, conflicting cues |

## Project Structure

```
├── environment/
│   ├── attention_env.py    # Main RL environment (OpenEnv API)
│   └── dynamics.py         # Focus/stress dynamics and reward function
├── tasks/
│   ├── easy.py             # Easy difficulty task
│   ├── medium.py           # Medium difficulty task
│   └── hard.py             # Hard difficulty task
├── grader/
│   └── grader.py           # Episode scoring (0.0 - 1.0)
├── baseline/
│   └── agent.py            # Rule-based and random baseline agents
├── data/
│   └── scenarios.py        # Notification generation and templates
├── main.py                 # Entry point
├── openenv.yaml            # Environment metadata and task definitions
├── Dockerfile              # Container deployment
└── requirements.txt
```

## How to Run

### Local

```bash
pip install -r requirements.txt

# Run all tasks with baseline agents
python main.py

# Run a detailed example episode
python main.py --example

# JSON output for programmatic use
python main.py --json
```

### Docker

```bash
docker build -t attention-manager .
docker run attention-manager
```

### Hugging Face Spaces

Push this repo to a Hugging Face Space with Docker SDK enabled. The Dockerfile is ready for deployment.

## Extending

To implement your own agent, create a function with this signature:

```python
def my_agent(obs: dict) -> int:
    """
    Args:
        obs: observation dict with focus_level, stress_level, notification, etc.
    Returns:
        action: 0 (show_now), 1 (delay), 2 (batch), 3 (ignore)
    """
    # Your policy here
    return action
```

Then run it through a task:

```python
from tasks import EasyTask

task = EasyTask(seed=42)
result = task.run(my_agent)
print(f"Score: {result['score']}")
```
