"""
Hard task: highly noisy stream with conflicting priorities.
Priority scores have significant noise, categories are ambiguous.
"""

from environment.attention_env import AttentionEnv
from grader.grader import grade_episode


class HardTask:
    name = "hard"
    description = "Noisy priority signals with conflicting cues. Requires nuanced decision-making."
    difficulty = "hard"

    def __init__(self, seed: int = 999):
        self.env = AttentionEnv(
            num_notifications=50,
            difficulty="hard",
            seed=seed,
        )

    def run(self, agent_fn) -> dict:
        obs = self.env.reset()
        episode_log = []

        while not obs["done"]:
            action = agent_fn(obs)
            obs, reward, done, info = self.env.step(action)
            episode_log.append(info)

        score = grade_episode(self.env, episode_log, difficulty="hard")
        return {
            "score": score,
            "total_reward": self.env.total_reward,
            "final_focus": self.env.focus,
            "final_stress": self.env.stress,
            "steps": len(episode_log),
        }
