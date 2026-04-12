"""Tests for the AttentionEnv RL environment."""

import pytest
from environment.attention_env import AttentionEnv
from environment.dynamics import SHOW_NOW, DELAY, BATCH, IGNORE, ACTION_NAMES


class TestAttentionEnvInit:
    def test_default_init(self):
        env = AttentionEnv()
        assert env.num_notifications == 40
        assert env.difficulty == "easy"
        assert env.done is True

    def test_custom_init(self):
        env = AttentionEnv(num_notifications=10, difficulty="hard", seed=42)
        assert env.num_notifications == 10
        assert env.difficulty == "hard"
        assert env.seed == 42


class TestAttentionEnvReset:
    def test_reset_returns_observation(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        obs = env.reset()
        assert isinstance(obs, dict)
        assert obs["focus_level"] == 70.0
        assert obs["stress_level"] == 20.0
        assert obs["time_step"] == 0
        assert obs["total_steps"] == 5
        assert obs["done"] is False
        assert obs["notification"] is not None

    def test_reset_initializes_state(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        assert env.focus == 70.0
        assert env.stress == 20.0
        assert env.step_count == 0
        assert len(env.action_history) == 0
        assert env.total_reward == 0.0
        assert env.done is False

    def test_reset_is_deterministic_with_seed(self):
        env1 = AttentionEnv(num_notifications=10, seed=42)
        env2 = AttentionEnv(num_notifications=10, seed=42)
        obs1 = env1.reset()
        obs2 = env2.reset()
        assert obs1["notification"] == obs2["notification"]


class TestAttentionEnvStep:
    def test_step_returns_correct_tuple(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        obs, reward, done, info = env.step(SHOW_NOW)
        assert isinstance(obs, dict)
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_step_advances_time(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        obs, _, _, _ = env.step(SHOW_NOW)
        assert obs["time_step"] == 1

    def test_step_records_action(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        env.step(DELAY)
        assert env.action_history == [DELAY]

    def test_episode_terminates(self):
        env = AttentionEnv(num_notifications=3, seed=1)
        env.reset()
        for _ in range(3):
            obs, _, done, _ = env.step(IGNORE)
        assert done is True
        assert obs["done"] is True

    def test_step_after_done_raises(self):
        env = AttentionEnv(num_notifications=1, seed=1)
        env.reset()
        env.step(SHOW_NOW)
        with pytest.raises(RuntimeError):
            env.step(SHOW_NOW)

    def test_invalid_action_raises(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        with pytest.raises(ValueError):
            env.step(5)

    def test_focus_decreases_on_show_now(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        initial_focus = env.focus
        env.step(SHOW_NOW)
        # Focus should decrease (even accounting for recovery)
        assert env.focus < initial_focus

    def test_focus_preserved_on_ignore(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        initial_focus = env.focus
        env.step(IGNORE)
        # Focus should be >= initial (ignore has 0 cost, plus recovery)
        assert env.focus >= initial_focus

    def test_all_actions_valid(self):
        """All 4 actions should execute without error."""
        for action in [SHOW_NOW, DELAY, BATCH, IGNORE]:
            env = AttentionEnv(num_notifications=5, seed=1)
            env.reset()
            obs, reward, done, info = env.step(action)
            assert info["action_name"] == ACTION_NAMES[action]


class TestAttentionEnvState:
    def test_state_matches_obs(self):
        env = AttentionEnv(num_notifications=5, seed=1)
        env.reset()
        env.step(BATCH)
        assert env.state() == env._get_obs()

    def test_focus_and_stress_bounded(self):
        """Focus and stress should always stay in [0, 100]."""
        env = AttentionEnv(num_notifications=50, difficulty="hard", seed=42)
        env.reset()
        for _ in range(50):
            if env.done:
                break
            env.step(SHOW_NOW)  # Aggressive action to stress-test bounds
        assert 0.0 <= env.focus <= 100.0
        assert 0.0 <= env.stress <= 100.0

    def test_action_history_capped_at_5(self):
        env = AttentionEnv(num_notifications=10, seed=1)
        obs = env.reset()
        for i in range(8):
            if obs["done"]:
                break
            obs, _, _, _ = env.step(i % 4)
        assert len(obs["action_history"]) <= 5
