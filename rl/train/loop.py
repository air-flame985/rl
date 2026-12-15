"""The policy training loop: rollout → score → pack → step → swap.

Every part of this has been built and checked separately. What this module adds
is the order they run in, and the order is where the remaining mistakes live.

One step:

1. Mix active questions with due replay questions from the curriculum.
2. Roll out G trajectories each, against the vLLM server currently serving the
   latest adapter — so the data is on-policy with respect to the weights being
   updated.
3. Score with the verifiers. The curriculum also needs the keep flags in step 5.
4. Pack into token sequences with loss masks (§`template.pack`).
5. Group-normalise rewards into advantages, dropping degenerate groups.
6. One optimiser update per packed batch with signal.
7. Save the LoRA adapter and swap it into the server, so step *k+1* samples
   from the weights step *k* produced.

Step 7 is what keeps the run on-policy, and skipping it is the most expensive
silent failure available here: training proceeds, the loss moves, and every
rollout after step 1 comes from the base model. `lora_serve.check_runtime_lora`
is called once before the loop for exactly that reason.

**The reference model for the KL term is the base model with the adapter
switched off**, via `peft`'s `disable_adapter()`. A separate frozen copy would
double the weights in VRAM for no benefit — LoRA already keeps the base intact,
so the reference is one context manager away.

The torch-dependent work is isolated behind `TrainHooks` so the orchestration —
sampling, curriculum updates, metric accumulation, warnings — is exercised by
the check script with stubs on a machine with no GPU. The parts that genuinely
need a card are the three hook calls, and nothing else.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import logging
import random
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Protocol

from rl.train import gigpo
from rl.train import metrics as metrics_mod
from rl.train import pack as packer
from rl.train.curriculum import CurriculumConfig, CurriculumPool

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rl.rollout.trajectory import Trajectory


@dataclass
class LoopConfig:
    steps: int = 500
    questions_per_step: int = 8
    group_size: int = 8                 # G
    batch_size: int = 8
    concurrency: int = 16
    eval_every: int = 25
    save_every: int = 1
    seed: int = 0
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    gigpo_config: gigpo.Config | None = None


class TrainHooks(Protocol):
    """The three things that need a GPU. Everything else is plain Python."""

    def forward_backward(self, batch: packer.Batch, advantages: list[float] | list[list[float]],
                         keep: list[bool]) -> dict:
        """One optimiser step over `batch`, weighted by `advantages`.

        `keep[i]` is False for samples in degenerate groups; the hook should
        exclude them rather than multiply by a zero advantage, so they do not
        dilute the token-level denominator.

        Returns metrics (loss, kl, entropy, clip_fraction…).
        """
        ...

    def publish(self, step: int) -> str:
        """Save the adapter and swap it into the rollout server. Returns its name."""
        ...

    def evaluate(self, step: int) -> dict:
        """Score the dev split with the current weights."""
        ...


@dataclass
class LoopState:
    pool: CurriculumPool
    log: metrics_mod.MetricLog
    rng: random.Random
    adapter: str = ""
    eval_history: list[dict] = field(default_factory=list)


def group_rewards(trajectories: list[Trajectory]) -> dict[str, list[float]]:
    """Rewards grouped by question, preserving rollout order within a group."""
    grouped: dict[str, list[float]] = {}
    for trajectory in trajectories:
        grouped.setdefault(trajectory.task_id, []).append(
            float((trajectory.reward or {}).get("total") or 0.0)
        )
    return grouped


def all_zero_fraction(grouped: dict[str, list[float]], threshold: float = 1e-6) -> float:
    """Equal terminal rewards. GiGPO may still find differences after discounting."""
    if not grouped:
        return 0.0
    degenerate = sum(
        1 for rewards in grouped.values()
        if max(rewards) - min(rewards) < threshold
    )
    return degenerate / len(grouped)


def _update_curriculum(pool, chosen_ids, usable, group_size, packed_counts, signal_ids, row):
    outcomes = defaultdict(list)
    for trajectory in usable:
        correct = (trajectory.reward or {}).get("correct")
        if isinstance(correct, bool):
            outcomes[trajectory.task_id].append(correct)

    for key in chosen_ids:
        before = pool.status(key)
        flags = outcomes[key]
        complete = len(flags) == group_size
        row.curriculum_incomplete += not complete
        row.replay_questions += before == "hard"
        row.easy_probes += before == "easy"
        # Missing packed samples make an all-correct group's signal uncertain.
        signal = key in signal_ids
        if not signal and packed_counts[key] != group_size:
            signal = None
        pool.observe_group(key, flags, expected=group_size, has_signal=signal)
        after = pool.status(key)
        row.replay_reactivated += before == "hard" and after == "active"
        row.replay_failed += before == "hard" and complete and not any(flags)
        row.curriculum_new_hard += before != "hard" and after == "hard"

    # Outcomes came from the policy at the start of this round.
    pool.updates += row.optimizer_steps
    summary = pool.summary()
    row.curriculum_active = summary["active"]
    row.curriculum_hard = summary["too_hard"]
    row.curriculum_easy = summary["too_easy"]
    row.curriculum_hard_due = summary["hard_due"]
    row.curriculum_updates = pool.updates


def run(
    tasks: list[dict],
    hooks: TrainHooks,
    rollout: Callable[[list[dict], int], list[Trajectory]],
    config: LoopConfig | None = None,
    metrics_path: str = "",
    snapshot=None,
) -> LoopState:
    """Drive GRPO training.

    `rollout(tasks, group_size) -> trajectories` is injected: during training it
    drives the harness loop against vLLM, and during a check it returns canned
    trajectories. Keeping it a parameter is what makes this function testable
    without a GPU, and it costs nothing at runtime.
    """
    cfg = config or LoopConfig()
    by_id = {task["task_id"]: task for task in tasks}
    state = LoopState(
        pool=CurriculumPool(list(by_id), cfg.curriculum),
        log=metrics_mod.MetricLog(path=metrics_path),
        rng=random.Random(cfg.seed),
    )

    start = snapshot.restore(state) if snapshot else 0
    for step in range(start, cfg.steps):
        started = time.monotonic()

        chosen_ids = state.pool.sample(cfg.questions_per_step, state.rng)
        if not chosen_ids:
            raise RuntimeError("没有可采样的题目，请检查训练切分或启用困难题回放")
        if state.pool.forced_probe:
            logger.warning("[step %d] 活跃池为空且无题到期，提前复查一道题", step)
        chosen = [by_id[task_id] for task_id in chosen_ids]
        trajectories = rollout(chosen, cfg.group_size)
        rollout_seconds = time.monotonic() - started

        usable = [t for t in trajectories if t.ok]
        grouped = group_rewards(usable)

        metrics_class = metrics_mod.StepMetrics if cfg.gigpo_config is None else gigpo.Metrics
        row = metrics_class(
            step=step,
            groups=len(grouped),
            all_zero_groups=all_zero_fraction(grouped),
            sampled_questions=len(chosen_ids),
            replay_forced=state.pool.forced_probe,
            replay_ratio=cfg.curriculum.replay_ratio,
            rollout_seconds=round(rollout_seconds, 2),
            adapter=state.adapter,
            **metrics_mod.from_rewards([t.reward for t in usable]),
        )

        if cfg.gigpo_config is None:
            batches = packer.build_batches(usable, batch_size=cfg.batch_size)
        else:
            row.gigpo_skip_initial = cfg.gigpo_config.skip_initial
            row.gigpo_gamma = cfg.gigpo_config.gamma
            row.gigpo_step_weight = cfg.gigpo_config.step_weight
            batches = packer.build_batches(usable, batch_size=cfg.batch_size, capture_turns=True)
        row.rollout_samples = len(trajectories)
        row.usable_samples = len(usable)
        row.packed_samples = sum(len(batch.samples) for batch in batches)
        if not row.packed_samples and any(getattr(t, "sampled", None) for t in usable):
            raise RuntimeError("整轮在线轨迹均无法打包，请检查采样 token 对齐及 8192 长度上限")
        train_started = time.monotonic()
        trained_tokens = 0
        updated = False
        packed_counts = Counter()
        signal_ids = set()
        for batch in batches:
            # Advantages are computed here, not in the hook: every group is
            # whole within one batch (`build_batches` guarantees it), so the
            # baseline is the group's real mean rather than whichever part of it
            # happened to land here. Doing it in the loop also keeps the group
            # logic on the testable side of the GPU boundary.
            if cfg.gigpo_config is None:
                advantages, keep = packer.group_advantages(
                    [s.reward for s in batch.samples], batch.group_ids())
            else:
                result = gigpo.estimate(batch, cfg.gigpo_config)
                advantages, keep = result.tokens, result.keep
                row.gigpo_post_first_turns += result.post_first_turns
                row.gigpo_matched_post_first_turns += result.matched_post_first_turns
                row.gigpo_nonzero_post_first_turns += result.nonzero_post_first_turns
                row.gigpo_cross_trajectory_nonzero_turns += result.cross_trajectory_nonzero_turns
                row.gigpo_no_signal_groups += result.no_signal_groups
            for sample, kept in zip(batch.samples, keep):
                packed_counts[sample.task_id] += 1
                if kept:
                    signal_ids.add(sample.task_id)
            if not any(keep):
                # Every group in this batch was degenerate. Stepping on it would
                # apply a zero gradient and still pay for the forward pass.
                continue
            stats = hooks.forward_backward(batch, advantages, keep)
            updated = True
            tokens = sum(sum(s.mask[1:]) for s, k in zip(batch.samples, keep) if k)
            row.optimizer_steps += 1
            # Each packed batch is an optimizer update. Report token-weighted
            # means over the rollout round and the largest pre-clip grad norm.
            for key in ("loss", "kl", "clip_fraction", "mean_ratio", "entropy"):
                if stats and key in stats:
                    total = getattr(row, key) * trained_tokens + stats[key] * tokens
                    setattr(row, key, total / max(1, trained_tokens + tokens))
            row.grad_norm = max(row.grad_norm, (stats or {}).get("grad_norm", 0.0))
            trained_tokens += tokens
        row.train_seconds = round(time.monotonic() - train_started, 2)
        row.trainable_tokens = trained_tokens
        _update_curriculum(state.pool, chosen_ids, usable, cfg.group_size,
                           packed_counts, signal_ids, row)

        if updated and (step + 1) % cfg.save_every == 0:
            # Swapping is what keeps the next step on-policy. Without it the
            # run trains one thing and samples another, silently.
            state.adapter = hooks.publish(step + 1)
            row.adapter = state.adapter

        if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
            result = hooks.evaluate(step + 1)
            result["step"] = step + 1
            state.eval_history.append(result)
            row.eval_n = int(result.get("n") or 0)
            row.eval_errors = int(result.get("errors") or 0)
            row.eval_pass_at_1 = float(result.get("pass@1") or 0.0)
            row.eval_mean_reward = float(result.get("mean_reward") or 0.0)
            row.eval_format_valid = float(result.get("format_valid") or 0.0)
            row.eval_gave_up = float(result.get("gave_up") or 0.0)
            row.eval_mean_tool_calls = float(result.get("mean_tool_calls") or 0.0)
            logger.info("[step %d] dev: %s", step + 1, result)

        # Persist only after publish/eval so one row is a complete snapshot of
        # the step. The file is flushed by MetricLog and can be tailed live.
        state.log.append(row)
        if snapshot and (step == 0 or (step + 1) % snapshot.every == 0 or step + 1 == cfg.steps):
            snapshot.save(state, step + 1)
        for warning in state.log.warnings(row, warn_zero_groups=cfg.gigpo_config is None):
            logger.warning("[step %d] %s", step, warning)

        if cfg.gigpo_config is not None and not updated:
            logger.warning("[step %d] GiGPO 无可训练的合成 advantage，跳过更新", step)

    return state
