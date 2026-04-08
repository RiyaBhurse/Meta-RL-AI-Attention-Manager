"""
Main entry point: run baseline agents through all task difficulties and print results.
"""

import sys
import json

from tasks import EasyTask, MediumTask, HardTask
from baseline.agent import baseline_agent, random_agent


def run_all_tasks(agent_fn, agent_name: str):
    print(f"\n{'='*60}")
    print(f"  Agent: {agent_name}")
    print(f"{'='*60}")

    tasks = [
        ("Easy", EasyTask(seed=42)),
        ("Medium", MediumTask(seed=123)),
        ("Hard", HardTask(seed=999)),
    ]

    results = {}
    for task_name, task in tasks:
        result = task.run(agent_fn)
        results[task_name] = result

        print(f"\n  [{task_name}]")
        print(f"    Score:        {result['score']:.4f}")
        print(f"    Total Reward: {result['total_reward']:.4f}")
        print(f"    Final Focus:  {result['final_focus']:.1f}")
        print(f"    Final Stress: {result['final_stress']:.1f}")
        print(f"    Steps:        {result['steps']}")

    return results


def run_example_episode():
    """Run and display a detailed example episode."""
    from environment.attention_env import AttentionEnv

    print("\n" + "="*60)
    print("  Example Episode (Easy, Baseline Agent)")
    print("="*60)

    env = AttentionEnv(num_notifications=10, difficulty="easy", seed=7)
    obs = env.reset()

    print(f"\n  Initial State: Focus={obs['focus_level']}, Stress={obs['stress_level']}")
    print(f"  Notifications: {obs['total_steps']}")
    print()

    step = 0
    while not obs["done"]:
        notif = obs["notification"]
        action = baseline_agent(obs)

        obs, reward, done, info = env.step(action)
        step += 1

        print(f"  Step {step:2d} | {notif['app']:12s} | {notif['type']:12s} | "
              f"pri={notif['priority']:.2f} | action={info['action_name']:8s} | "
              f"reward={reward:+.3f} | focus={obs['focus_level']:5.1f} | "
              f"stress={obs['stress_level']:5.1f}")

    print(f"\n  Episode complete. Total reward: {env.total_reward:.4f}")


def main():
    if "--example" in sys.argv:
        run_example_episode()
        return

    if "--json" in sys.argv:
        # JSON output mode for programmatic use
        results = {}
        results["baseline"] = run_all_tasks(baseline_agent, "Baseline (Rule-Based)")
        results["random"] = run_all_tasks(random_agent, "Random")
        print("\n" + json.dumps(results, indent=2, default=str))
        return

    # Default: run both agents
    run_all_tasks(baseline_agent, "Baseline (Rule-Based)")
    run_all_tasks(random_agent, "Random")

    # Show example episode
    run_example_episode()


if __name__ == "__main__":
    main()
