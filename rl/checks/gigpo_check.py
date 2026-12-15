"""Offline checks for the optional GiGPO path: python -m rl.checks.gigpo_check."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rl.train import gigpo, loop, pack


START = ((), ())
OBSERVATION = (("shared result",), ())


def make_sample(reward, *, task_id="q", remaining=0, anchor=OBSERVATION):
    return pack.Sample(
        task_id=task_id, token_ids=[1, 2, 4, 3], mask=[0, 1, 0, 1],
        reward=reward, logp_old=[0.0, -2.0, 0.0, -1.5],
        turns=[
            gigpo.Turn(1, 2, START, remaining + 1, True),
            gigpo.Turn(3, 4, anchor, remaining, False),
        ],
    )


class CreditChecks(unittest.TestCase):
    def test_anchors_use_prior_observations_and_ignore_only_search_echo(self):
        def turns(query, opened):
            messages = [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Search"},
                {"role": "tool",
                 "content": f"检索「{query}」，1 条结果：\n\n1. [aaaaaaaaaaaa] X\n   Snippet"},
                {"role": "assistant", "content": "Open"},
                {"role": "tool", "content": f"编号 {opened}\n标题 X\n正文\nEvidence"},
                {"role": "assistant", "content": "Next"},
            ]
            # Middle assistant message has no trainable span. It still affects
            # the first action's horizon and the following turn's observation.
            spans = [SimpleNamespace(message_index=1, start=1, end=2),
                     SimpleNamespace(message_index=5, start=6, end=9)]
            all_spans = spans[:1] + [SimpleNamespace(message_index=3, start=3, end=4)] + spans[1:]
            return gigpo.locate_turns(messages, all_spans), gigpo.locate_turns(messages, spans)

        full, missing_middle = turns("query A", "aaaaaaaaaaaa")
        other, _ = turns("query B", "bbbbbbbbbbbb")
        self.assertEqual(full[0].anchor, START)
        self.assertEqual(full[1].anchor, other[1].anchor)
        self.assertNotEqual(full[2].anchor, other[2].anchor)
        self.assertEqual([t.steps_to_terminal for t in missing_middle], [2, 0])

    def test_both_levels_only_subtract_means(self):
        batch = pack.Batch([make_sample(1.12), make_sample(1.10)])
        result = gigpo.estimate(batch, gigpo.Config(gamma=1.0))
        self.assertEqual(result.keep, [True, True])
        for row, expected in zip(result.tokens, (0.02, -0.02)):
            self.assertEqual(row[0], 0.0)
            self.assertEqual(row[2], 0.0)
            self.assertAlmostEqual(row[1], expected)
            self.assertAlmostEqual(row[3], expected)

    def test_equal_positive_episode_rewards_can_have_different_step_credit(self):
        batch = pack.Batch([make_sample(1.0), make_sample(1.0, remaining=2)])
        result = gigpo.estimate(batch, gigpo.Config(gamma=0.95))
        self.assertEqual(result.keep, [True, True])
        self.assertAlmostEqual(result.tokens[0][3], (1 - 0.95 ** 2) / 2)
        self.assertAlmostEqual(result.tokens[1][3], -(1 - 0.95 ** 2) / 2)
        self.assertEqual(result.matched_post_first_turns, 2)
        self.assertEqual(result.nonzero_post_first_turns, 2)
        self.assertEqual(gigpo.estimate(batch, gigpo.Config(gamma=1.0)).keep, [False, False])
        self.assertEqual(gigpo.estimate(batch, gigpo.Config(step_weight=0)).keep, [False, False])

    def test_unmatched_anchors_and_other_tasks(self):
        other_anchor = (("different evidence",), ())
        batch = pack.Batch([make_sample(1.0), make_sample(0.0, anchor=other_anchor),
                            make_sample(1.0, task_id="other")])
        result = gigpo.estimate(batch, gigpo.Config(gamma=1.0))
        self.assertEqual(result.tokens[0], [0.0, 1.0, 0.0, 0.5])
        self.assertEqual(result.tokens[1], [0.0, -1.0, 0.0, -0.5])
        self.assertEqual(result.tokens[2], [0.0] * 4)
        self.assertEqual(result.keep, [True, True, False])
        self.assertEqual(result.matched_post_first_turns, 0)
        self.assertEqual(result.no_signal_groups, 1)

    def test_initial_ablation_and_cross_trajectory_coverage(self):
        batch = pack.Batch([make_sample(1), make_sample(0)])
        result = gigpo.estimate(batch, gigpo.Config(gamma=1, skip_initial=True))
        self.assertEqual(result.tokens[0], [0.0, 0.5, 0.0, 1.0])
        self.assertEqual(result.cross_trajectory_nonzero_turns, 2)
        solo = make_sample(1)
        solo.turns[0] = gigpo.Turn(1, 2, OBSERVATION, 1, False)
        result = gigpo.estimate(pack.Batch([solo]), gigpo.Config())
        self.assertEqual(result.nonzero_post_first_turns, 2)
        self.assertEqual(result.cross_trajectory_nonzero_turns, 0)

    def test_logp_rejects_changed_targets_and_preserves_zero(self):
        packed = SimpleNamespace(token_ids=[1, 2, 3], segments=[SimpleNamespace(start=1, end=3)])
        record = dict(prompt_token_ids=[1], completion_token_ids=[9, 3], logp_old=[-1.0, -0.2])
        self.assertEqual(pack._place_logprobs(packed, [record]), [])
        record.update(completion_token_ids=[2, 3], logp_old=[0.0])
        mask = [0, 1, 1]
        self.assertEqual(pack._place_logprobs(packed, [record], mask=mask), [0.0] * 3)
        self.assertEqual(mask, [0, 1, 0])

    def test_round_metrics_and_dev_survive_publish(self):
        batches = [pack.Batch([make_sample(1), make_sample(0)]) for _ in range(2)]
        for sample in batches[1].samples:
            sample.mask[3] = 0
        updates = iter([{"loss": 1, "grad_norm": 3}, {"loss": 4, "grad_norm": 1}])
        hooks = SimpleNamespace(
            forward_backward=lambda *args: next(updates), publish=lambda step: "saved",
            evaluate=lambda step: {"n": 4, "errors": 1, "pass@1": 0.5})
        with patch.object(pack, "build_batches", return_value=batches):
            state = loop.run([{"task_id": "q"}], hooks, lambda *_: [],
                             loop.LoopConfig(steps=1, eval_every=1, gigpo_config=gigpo.Config()))
        row = state.log.rows[0]
        self.assertEqual((row.optimizer_steps, row.loss, row.grad_norm), (2, 2, 3))
        self.assertEqual((row.adapter, row.eval_errors, row.eval_pass_at_1), ("saved", 1, 0.5))

    def test_microbatch_coverage_and_synchronization(self):
        from rl.train.distributed import local_microbatches
        for world in (1, 2, 3, 4):
            for n in range(1, 18):
                for size in (1, 2, 3):
                    plans = [list(local_microbatches(n, size, r, world)) for r in range(world)]
                    self.assertEqual(len({len(plan) for plan in plans}), 1)
                    indices = [i for plan in plans for ids, pad in plan if not pad for i in ids]
                    self.assertEqual(sorted(indices), list(range(n)))

    def test_loop_keeps_baseline_and_only_gigpo_requests_turns(self):
        samples = [make_sample(1.0), make_sample(0.0)]
        trajectories = [SimpleNamespace(task_id="q", ok=True, reward={"total": s.reward})
                        for s in samples]
        tasks = [{"task_id": "q"}]
        batches = [pack.Batch(samples)]
        for config in (None, gigpo.Config(gamma=1.0)):
            with self.subTest(gigpo=config is not None):
                seen = []
                hooks = SimpleNamespace(
                    forward_backward=lambda batch, adv, keep: seen.append((adv, keep)),
                    publish=lambda step: f"adapter-{step}",
                )
                with patch.object(pack, "build_batches", return_value=batches) as build:
                    state = loop.run(tasks, hooks, lambda *_: trajectories,
                                     loop.LoopConfig(steps=1, eval_every=0, gigpo_config=config))
                self.assertEqual(state.adapter, "adapter-1")
                if config is None:
                    build.assert_called_once_with(trajectories, batch_size=8)
                    self.assertEqual(seen[0], pack.group_advantages([1.0, 0.0], [0, 0]))
                    self.assertNotIn("gigpo_gamma", state.log.rows[0].to_dict())
                else:
                    build.assert_called_once_with(trajectories, batch_size=8, capture_turns=True)
                    self.assertEqual(seen[0], ([[0.0, 1.0, 0.0, 1.0], [0.0, -1.0, 0.0, -1.0]],
                                               [True, True]))
                    self.assertEqual(state.log.rows[0].gigpo_nonzero_post_first_turns, 2)


@unittest.skipUnless(find_spec("torch"), "需要 CPU 版 PyTorch 验证 loss 和反向传播")
class TokenLossChecks(unittest.TestCase):
    def test_dense_sparse_and_baseline_agree_for_scalar_advantage(self):
        import torch
        from rl.train import grpo

        generator = torch.Generator().manual_seed(3)
        logits = torch.randn((2, 5, 7), generator=generator, requires_grad=True)
        ids = torch.tensor([[1, 2, 3, 4, 5], [1, 6, 3, 2, 0]])
        mask = torch.tensor([[0, 1, 0, 1, 1], [0, 1, 1, 0, 0]])
        positions = grpo.selected_positions(mask)
        scalar = torch.tensor([0.5, -0.3])
        token = scalar[:, None].expand_as(ids)
        cfg = grpo.GRPOConfig()
        old = grpo.token_logprobs(logits.detach() + 0.2, ids)
        ref = grpo.token_logprobs(logits.detach().roll(1, dims=-1), ids)
        baseline, _ = grpo.masked_token_loss(logits, ids, mask, scalar, old, ref, cfg)
        dense, _ = gigpo.token_loss(logits, ids, mask, token, old, ref, cfg)
        sparse, _ = gigpo.token_loss(logits[:, positions], ids, mask, token, old,
                                     ref[:, positions + 1], cfg, positions)
        torch.testing.assert_close(dense, baseline)
        torch.testing.assert_close(sparse, baseline)

    def test_token_advantage_targets_shifted_actions_and_masks_observations(self):
        import torch
        from rl.train import grpo

        logits = torch.zeros((1, 4, 5), requires_grad=True)
        ids = torch.tensor([[1, 2, 4, 3]])
        mask = torch.tensor([[0, 1, 0, 1]])
        advantages = torch.tensor([[99.0, 0.2, 99.0, -0.8]])
        old = grpo.token_logprobs(logits.detach(), ids)
        loss, _ = gigpo.token_loss(logits, ids, mask, advantages, old, None, grpo.GRPOConfig())
        loss.backward()
        self.assertLess(logits.grad[0, 0, 2].item(), 0)
        self.assertGreater(logits.grad[0, 2, 3].item(), 0)
        self.assertAlmostEqual(logits.grad[0, 2, 3].item() / logits.grad[0, 0, 2].item(), -4.0)
        self.assertEqual(logits.grad[0, 1].abs().sum().item(), 0)

    def test_two_rank_mean_gradient_matches_single_rank(self):
        import torch
        from rl.train import grpo
        from rl.train.policy_model import ModelConfig, PolicyModel

        short = pack.Sample("q", [1, 5], [0, 1], 0,
                            turns=[gigpo.Turn(1, 2, START, 0, True)])
        batch = pack.Batch([make_sample(1), short, make_sample(0)])
        for sample in batch.samples:
            sample.logp_old = []
        adv = gigpo.estimate(batch, gigpo.Config())

        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Embedding(7, 7)
                torch.nn.init.zeros_(self.table.weight)

            def forward(self, input_ids, attention_mask, logits_to_keep):
                return SimpleNamespace(logits=self.table(input_ids[:, logits_to_keep]))

        def gradient(rank):
            trainer = PolicyModel.__new__(PolicyModel)
            trainer.config = ModelConfig(micro_batch_size=1, max_grad_norm=100)
            trainer.model, trainer.torch = TinyPolicy(), torch
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0)
            trainer.device, trainer.pad_token_id, trainer.sparse_logits = "cpu", 0, True
            trainer.accelerator = None if rank is None else SimpleNamespace(
                num_processes=2, process_index=rank, backward=lambda x: x.backward(),
                clip_grad_norm_=torch.nn.utils.clip_grad_norm_,
                reduce=lambda values, reduction: values)
            trainer.gigpo_step(batch, adv.tokens, adv.keep, grpo.GRPOConfig(kl_coef=0))
            return trainer.model.table.weight.grad

        expected = gradient(None)
        self.assertGreater(expected.norm().item(), 0)
        torch.testing.assert_close((gradient(0) + gradient(1)) / 2, expected)

    def test_trainer_step_pads_ragged_advantages_and_updates(self):
        import torch
        from rl.train import grpo
        from rl.train.policy_model import ModelConfig, PolicyModel

        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Embedding(7, 7)
                torch.nn.init.zeros_(self.table.weight)

            def forward(self, input_ids, attention_mask, logits_to_keep=None):
                if logits_to_keep is not None:
                    input_ids = input_ids[:, logits_to_keep]
                return SimpleNamespace(logits=self.table(input_ids))

        first = make_sample(1.0)
        second = pack.Sample("q", [1, 5], [0, 1], 0.0)
        batch = pack.Batch([first, second])
        weights = []
        for sparse in (False, True):
            trainer = PolicyModel.__new__(PolicyModel)
            trainer.config = ModelConfig(micro_batch_size=2)
            trainer.model = TinyPolicy()
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
            trainer.accelerator, trainer.sparse_logits = None, sparse
            trainer.device, trainer.pad_token_id = "cpu", 0
            # No recorded values in this unit test, so the shared fallback uses
            # the frozen current model. Real rollout samples carry logp_old.
            first.logp_old = []
            trainer.torch = torch
            stats = trainer.gigpo_step(batch, [[0.0, 0.2, 0.0, 0.4], [0.0, -0.6]],
                                       [True, True], grpo.GRPOConfig(kl_coef=0))
            self.assertEqual(stats["trainable_tokens"], 3)
            self.assertGreater(stats["grad_norm"], 0)
            weights.append(trainer.model.table.weight.detach().clone())
        torch.testing.assert_close(*weights)


if __name__ == "__main__":
    unittest.main(verbosity=2)
