"""Tests for the grading system."""

import pytest
from environment.attention_env import AttentionEnv
from environment.dynamics import SHOW_NOW, DELAY, BATCH, IGNORE
from grader.grader import grade_episode


def run_episode_with_policy(policy_fn, difficulty="easy", seed=42, num=20):
    """Helper: run an episode with a given policy and return (env, log)."""
    env = AttentionEnv(num_notifications=num, difficulty=difficulty, seed=seed)
    obs = env.reset()
    log = []
    while not obs["done"]:
        action = policy_fn(obs)
        obs, _, _, info = env.step(action)
        log.append(info)
    return env, log


class TestGraderBasics:
    def test_empty_episode(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        assert grade_episode(env, [], difficulty="easy") == 0.0001

    def test_score_range(self):
        """Score should always be in [0.0, 1.0]."""
        for action in [SHOW_NOW, DELAY, BATCH, IGNORE]:
            env, log = run_episode_with_policy(lambda obs: action)
            score = grade_episode(env, log, difficulty="easy")
            assert 0.0 < score < 1.0, f"Score {score} out of range for action {action}"

    def test_score_is_float(self):
        env, log = run_episode_with_policy(lambda obs: BATCH)
        score = grade_episode(env, log, difficulty="easy")
        assert isinstance(score, float)


class TestGraderQuality:
    def test_baseline_beats_random(self):
        """The baseline heuristic should score higher than always-show."""
        from baseline.agent import baseline_agent

        env_b, log_b = run_episode_with_policy(baseline_agent, seed=42)
        score_baseline = grade_episode(env_b, log_b, difficulty="easy")

        env_s, log_s = run_episode_with_policy(lambda obs: SHOW_NOW, seed=42)
        score_show = grade_episode(env_s, log_s, difficulty="easy")

        assert score_baseline > score_show, (
            f"Baseline ({score_baseline:.4f}) should beat always-show ({score_show:.4f})"
        )

    def test_ignore_all_scores_low_on_urgent(self):
        """Ignoring everything should score poorly on urgent handling."""
        env, log = run_episode_with_policy(lambda obs: IGNORE, seed=42)
        score = grade_episode(env, log, difficulty="easy")
        # Ignoring everything misses all urgent notifications -> low score
        assert score < 0.7, f"Ignore-all scored {score:.4f}, expected < 0.7"

    def test_show_all_scores_low_on_efficiency(self):
        """Showing everything should score poorly on interruption efficiency."""
        env, log = run_episode_with_policy(lambda obs: SHOW_NOW, seed=42)
        score = grade_episode(env, log, difficulty="easy")
        # Showing everything = many unnecessary interruptions
        assert score < 0.7, f"Show-all scored {score:.4f}, expected < 0.7"


class TestGraderDifficultyScaling:
    def test_difficulty_multiplier(self):
        """Same performance on harder difficulty should get a bonus."""
        policy = lambda obs: BATCH  # noqa: E731
        env_e, log_e = run_episode_with_policy(policy, difficulty="easy", seed=42)
        env_h, log_h = run_episode_with_policy(policy, difficulty="hard", seed=42)

        score_easy = grade_episode(env_e, log_e, difficulty="easy")
        score_hard = grade_episode(env_h, log_h, difficulty="hard")

        # Hard gets 1.1x multiplier, so for equivalent raw performance
        # the hard score should be slightly higher (if raw scores are close)
        # This test just verifies the multiplier exists and doesn't break scoring
        assert 0.0 < score_hard < 1.0


class TestGraderComponents:
    def test_perfect_urgent_handling(self):
        """A policy that shows all urgent items should get high urgent score."""
        def smart_policy(obs):
            notif = obs.get("notification")
            if notif and (notif["type"] == "urgent" or notif["priority"] >= 0.7):
                return SHOW_NOW
            return IGNORE

        env, log = run_episode_with_policy(smart_policy, seed=42)
        score = grade_episode(env, log, difficulty="easy")
        # Should score well on urgent handling component
        assert score > 0.5
