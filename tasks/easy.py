"""
Easy task: clear distinction between important and non-important notifications.
Mostly promotional/social noise with clearly urgent items interspersed.
"""

from environment.attention_env import AttentionEnv
from grader.grader import grade_episode


class EasyTask:
    name = "easy"
    description = "Clear priority signals. Obvious urgent vs non-important notifications."
    difficulty = "easy"

    def __init__(self, seed: int = 42):
        self.env = AttentionEnv(
            num_notifications=35,
            difficulty="easy",
            seed=seed,
        )

    def run(self, agent_fn) -> dict:
        """
        Run an agent through the task.

        agent_fn: callable that takes observation dict and returns action int (0-3)
        Returns: dict with score (0.0-1.0), reward, and episode details
        """
        obs = self.env.reset()
        episode_log = []

        while not obs["done"]:
            action = agent_fn(obs)
            obs, reward, done, info = self.env.step(action)
            episode_log.append(info)

        score = grade_episode(self.env, episode_log, difficulty="easy")
        return {
            "score": score,
            "total_reward": self.env.total_reward,
            "final_focus": self.env.focus,
            "final_stress": self.env.stress,
            "steps": len(episode_log),
        }
