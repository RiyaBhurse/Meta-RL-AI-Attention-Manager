"""
Medium task: mixed signals with moderate ambiguity.
Work notifications with varying priority, social messages from important contacts.
"""

from environment.attention_env import AttentionEnv
from grader.grader import grade_episode


class MediumTask:
    name = "medium"
    description = "Mixed signals with moderate ambiguity. Priorities overlap across categories."
    difficulty = "medium"

    def __init__(self, seed: int = 123):
        self.env = AttentionEnv(
            num_notifications=40,
            difficulty="medium",
            seed=seed,
        )

    def run(self, agent_fn) -> dict:
        obs = self.env.reset()
        episode_log = []

        while not obs["done"]:
            action = agent_fn(obs)
            obs, reward, done, info = self.env.step(action)
            episode_log.append(info)

        score = grade_episode(self.env, episode_log, difficulty="medium")
        return {
            "score": score,
            "total_reward": self.env.total_reward,
            "final_focus": self.env.focus,
            "final_stress": self.env.stress,
            "steps": len(episode_log),
        }
