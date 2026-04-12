"""Integration tests for task definitions and execution."""

import pytest
from tasks import EasyTask, MediumTask, HardTask
from tasks.task_definitions import (
    TASK_REGISTRY, META_RL_CONFIG, get_task, list_tasks,
)
from baseline.agent import baseline_agent, random_agent


class TestTaskRegistry:
    def test_all_difficulties_registered(self):
        assert "easy" in TASK_REGISTRY
        assert "medium" in TASK_REGISTRY
        assert "hard" in TASK_REGISTRY

    def test_registry_has_required_fields(self):
        for name, entry in TASK_REGISTRY.items():
            assert "class" in entry
            assert "difficulty" in entry
            assert "num_notifications" in entry
            assert "description" in entry
            assert "notification_distribution" in entry
            assert "priority_noise" in entry
            assert "success_criteria" in entry

    def test_notification_counts_increase(self):
        counts = [TASK_REGISTRY[d]["num_notifications"] for d in ["easy", "medium", "hard"]]
        assert counts == sorted(counts), f"Notification counts should increase: {counts}"

    def test_noise_increases(self):
        noises = [TASK_REGISTRY[d]["priority_noise"] for d in ["easy", "medium", "hard"]]
        assert noises == sorted(noises), f"Noise should increase: {noises}"

    def test_get_task(self):
        task = get_task("easy", seed=42)
        assert isinstance(task, EasyTask)

    def test_get_task_invalid(self):
        with pytest.raises(ValueError):
            get_task("impossible")


class TestMetaRLConfig:
    def test_meta_training_defined(self):
        assert "meta_training" in META_RL_CONFIG
        assert "tasks" in META_RL_CONFIG["meta_training"]
        assert "seeds" in META_RL_CONFIG["meta_training"]

    def test_meta_testing_defined(self):
        assert "meta_testing" in META_RL_CONFIG
        assert "tasks" in META_RL_CONFIG["meta_testing"]
        assert "seeds" in META_RL_CONFIG["meta_testing"]

    def test_train_test_seed_disjoint(self):
        train_seeds = set(META_RL_CONFIG["meta_training"]["seeds"])
        test_seeds = set(META_RL_CONFIG["meta_testing"]["seeds"])
        assert train_seeds.isdisjoint(test_seeds), "Train and test seeds must not overlap"

    def test_meta_objective_exists(self):
        assert "meta_objective" in META_RL_CONFIG
        assert len(META_RL_CONFIG["meta_objective"]) > 0


class TestTaskExecution:
    def test_easy_task_runs(self):
        task = EasyTask(seed=42)
        result = task.run(baseline_agent)
        assert "score" in result
        assert "total_reward" in result
        assert 0.0 <= result["score"] <= 1.0

    def test_medium_task_runs(self):
        task = MediumTask(seed=123)
        result = task.run(baseline_agent)
        assert 0.0 <= result["score"] <= 1.0

    def test_hard_task_runs(self):
        task = HardTask(seed=999)
        result = task.run(baseline_agent)
        assert 0.0 <= result["score"] <= 1.0

    def test_baseline_beats_random_on_easy(self):
        easy = EasyTask(seed=42)
        baseline_result = easy.run(baseline_agent)

        easy2 = EasyTask(seed=42)
        random_result = easy2.run(random_agent)

        assert baseline_result["score"] > random_result["score"], (
            f"Baseline ({baseline_result['score']:.4f}) should beat "
            f"random ({random_result['score']:.4f}) on Easy"
        )

    def test_task_result_fields(self):
        task = EasyTask(seed=42)
        result = task.run(baseline_agent)
        assert "score" in result
        assert "total_reward" in result
        assert "final_focus" in result
        assert "final_stress" in result
        assert "steps" in result
        assert result["steps"] == 35  # Easy has 35 notifications

    def test_different_seeds_give_different_results(self):
        r1 = EasyTask(seed=1).run(baseline_agent)
        r2 = EasyTask(seed=2).run(baseline_agent)
        # Different seeds should generally give different rewards
        # (not guaranteed but extremely likely)
        assert r1["total_reward"] != r2["total_reward"]
