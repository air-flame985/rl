"""CPU-only replay checks. Run with python -m rl.checks.curriculum_check."""
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rl.train import gigpo, loop, pack
from rl.train.curriculum import CurriculumConfig, CurriculumPool


def observe(pool, key, successes, *, size=8, signal=False):
    pool.observe_group(key, [True] * successes + [False] * (size - successes),
                       expected=8, has_signal=signal)


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(13)

    def test_failed_retries_back_off_and_success_resets(self):
        pool = CurriculumPool(["hard", "live"], CurriculumConfig(replay_ratio=1))
        for gap in (30, 60, 120, 200, 200):
            observe(pool, "hard", 0)
            pool.updates += gap - 1
            self.assertEqual(pool.sample(1, self.rng), ["live"])
            pool.updates += 1
            self.assertEqual(pool.sample(1, self.rng), ["hard"])
        observe(pool, "hard", 1)
        self.assertEqual(pool.status("hard"), "active")
        observe(pool, "hard", 0)
        pool.updates += 30
        self.assertEqual(pool.sample(1, self.rng), ["hard"])

    def test_fractional_budget_and_oldest_due_first(self):
        pool = CurriculumPool([str(i) for i in range(24)])
        for i in range(12):
            observe(pool, str(i), 0)
            pool.updates += 1
        pool.updates += 30
        retried = []
        for _ in range(10):
            ids = pool.sample(4, self.rng)
            self.assertEqual(len(set(ids)), 4)
            for key in ids:
                if pool.status(key) == "hard":
                    retried.append(key)
                    observe(pool, key, 1)
        self.assertEqual(retried, ["0", "1", "2", "3"])

    def test_no_burst_after_idle_period_or_disabled_replay(self):
        for ratio in (0, 0.1):
            pool = CurriculumPool([str(i) for i in range(40)], CurriculumConfig(replay_ratio=ratio))
            for i in range(20):
                observe(pool, str(i), 0)
            for _ in range(100):
                self.assertTrue(all(pool.status(q) == "active" for q in pool.sample(10, self.rng)))
            pool.updates = 31
            ids = pool.sample(10, self.rng)
            self.assertEqual(sum(pool.status(q) == "hard" for q in ids), int(10 * ratio))

    def test_incomplete_result_never_proves_failure_or_mastery(self):
        pool = CurriculumPool(["a"])
        observe(pool, "a", 0, size=7)
        self.assertEqual(pool.status("a"), "active")
        for _ in range(3):
            observe(pool, "a", 8, signal=None)
        self.assertEqual(pool.status("a"), "active")
        observe(pool, "a", 0)
        pool.updates = 30
        observe(pool, "a", 0, size=7)
        self.assertEqual(pool.summary()["hard_due"], 1)
        observe(pool, "a", 1, size=7)
        self.assertEqual(pool.status("a"), "active")

    def test_incomplete_group_breaks_easy_streak(self):
        pool = CurriculumPool(["a"])
        observe(pool, "a", 8)
        observe(pool, "a", 6, size=7)
        observe(pool, "a", 8)
        self.assertEqual(pool.status("a"), "active")
        observe(pool, "a", 8)
        self.assertEqual(pool.status("a"), "easy")
        observe(pool, "a", 6, size=7)
        self.assertEqual(pool.status("a"), "active")

    def test_easy_probe_and_reactivation(self):
        pool = CurriculumPool(["a", "live"])
        observe(pool, "a", 8)
        observe(pool, "a", 8, signal=True)
        observe(pool, "a", 8)
        self.assertEqual(pool.status("a"), "active")
        observe(pool, "a", 8)
        self.assertEqual(pool.status("a"), "easy")
        pool.updates = 99
        for _ in range(100):
            self.assertEqual(pool.sample(1, self.rng), ["live"])
        pool.updates = 100
        self.assertEqual(sum(pool.sample(1, self.rng) == ["a"] for _ in range(100)), 1)
        observe(pool, "a", 8, signal=True)
        self.assertEqual(pool.status("a"), "active")

    def test_empty_active_pool_does_not_spin_or_redraw_everything(self):
        pool = CurriculumPool(["a", "b", "c"])
        for key in pool.active_ids():
            observe(pool, key, 0)
        probes = []
        for _ in range(3):
            key, = pool.sample(4, self.rng)
            self.assertTrue(pool.forced_probe)
            probes.append(key)
            observe(pool, key, 0)
        self.assertEqual(len(set(probes)), 3)

    def test_validation(self):
        for params in [dict(replay_ratio=-0.1), dict(replay_ratio=1.01),
                       dict(cooldown=0), dict(cooldown=31, max_cooldown=30),
                       dict(easy_patience=0), dict(easy_cooldown=-1)]:
            with self.assertRaises(ValueError):
                CurriculumConfig(**params)


class LoopTests(unittest.TestCase):
    @staticmethod
    def hooks():
        return SimpleNamespace(forward_backward=lambda *_: {"grad_norm": 1.0},
                               publish=lambda step: f"adapter-{step}")

    def test_full_cycle_with_fresh_rollouts_and_optimizer_clock(self):
        calls = []
        def rollout(tasks, group_size):
            seen = {t["task_id"] for t in tasks}
            calls.append(seen)
            rows = []
            for key in sorted(seen):
                for i in range(group_size):
                    correct = i == 0 and (key == "live" or len(calls) == 4)
                    if len(calls) == 2:
                        correct = True  # equal rewards, no optimizer update
                    rows.append(SimpleNamespace(task_id=key, ok=True,
                                reward={"correct": correct, "total": 0.95 if correct else 0}))
            return rows

        def batches(rows, **_):
            return [pack.Batch([pack.Sample(t.task_id, [1, 2], [0, 1], t.reward["total"])
                                for t in rows])]

        cfg = loop.LoopConfig(steps=4, questions_per_step=2, eval_every=0,
                              curriculum=CurriculumConfig(cooldown=2))
        with patch.object(pack, "build_batches", side_effect=batches):
            state = loop.run([{"task_id": k} for k in ("live", "hard")],
                             self.hooks(), rollout, cfg)
        self.assertEqual(calls, [{"live", "hard"}, {"live"}, {"live"}, {"live", "hard"}])
        rows = state.log.rows
        self.assertEqual([r.curriculum_updates for r in rows], [1, 1, 2, 3])
        self.assertEqual([r.curriculum_hard for r in rows], [1, 1, 1, 0])
        self.assertEqual((rows[-1].replay_questions, rows[-1].replay_reactivated), (1, 1))

    def test_failed_episode_and_missing_correct_are_not_false(self):
        for failure in [dict(ok=False, reward={}), dict(ok=True, reward={"total": 0})]:
            rows = [SimpleNamespace(task_id="q", ok=True, reward={"correct": False, "total": 0})
                    for _ in range(7)] + [SimpleNamespace(task_id="q", **failure)]
            with patch.object(pack, "build_batches", return_value=[]):
                state = loop.run([{"task_id": "q"}], self.hooks(), lambda *_: rows,
                                 loop.LoopConfig(steps=1, eval_every=0))
            self.assertEqual(state.pool.active_ids(), ["q"])
            self.assertEqual(state.log.rows[0].curriculum_incomplete, 1)

    def test_all_correct_discount_signal_keeps_gigpo_active(self):
        rows = [SimpleNamespace(task_id="q", ok=True, reward={"correct": True, "total": 1})
                for _ in range(8)]
        samples = [pack.Sample("q", [1, 2], [0, 1], 1,
                              turns=[gigpo.Turn(1, 2, ((), ()), i % 2, True)])
                   for i in range(8)]
        for estimator, expected in [(None, "easy"), (gigpo.Config(), "active")]:
            with patch.object(pack, "build_batches", return_value=[pack.Batch(samples)]):
                state = loop.run([{"task_id": "q"}], self.hooks(), lambda *_: rows,
                                 loop.LoopConfig(steps=2, eval_every=0, gigpo_config=estimator))
            self.assertEqual(state.pool.status("q"), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
