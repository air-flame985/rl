"""Mean-centred GiGPO advantages for the frozen research environment."""
from collections import defaultdict
from dataclasses import dataclass
import math
import re

from rl.train.metrics import StepMetrics


Anchor = tuple[tuple[str, ...], tuple[str, ...]]
_SEARCH_HEADER = re.compile(r"\A检索「.*?」，\d+ 条结果：\n(?=\n1\. \[)", re.DOTALL)
_OPEN_HEADER = re.compile(r"\A编号 ([0-9a-f]{12})\n标题 ")
_SIGNAL_FLOOR = 1e-9


@dataclass(frozen=True)
class Config:
    gamma: float = 0.95
    step_weight: float = 1.0
    skip_initial: bool = False

    def __post_init__(self):
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("GiGPO gamma 必须满足 0 < gamma <= 1")
        if not math.isfinite(self.step_weight) or self.step_weight < 0:
            raise ValueError("GiGPO 步骤权重必须是有限的非负数")


@dataclass(frozen=True)
class Turn:
    start: int
    end: int
    anchor: Anchor
    steps_to_terminal: int
    is_initial: bool


def locate_turns(messages, segments) -> list[Turn]:
    """Match each generated token span to the observation before its action.

    Keep the last tool round's ordered results and the history of documents
    opened so far. A successful search echoes the query even when two queries
    return the exact same results, so ignore just that header. Leave error
    observations intact. Use projected messages so tool-call IDs, timestamps
    and future evidence never enter the anchor.
    """
    opened: set[str] = set()
    recent: list[str] = []
    states: dict[int, Anchor] = {}
    for index, message in enumerate(messages):
        if message["role"] == "tool":
            content = message["content"]
            if match := _OPEN_HEADER.match(content):
                opened.add(match.group(1))
            recent.append(_SEARCH_HEADER.sub("", content, count=1))
        elif message["role"] == "assistant":
            states[index] = (tuple(recent), tuple(sorted(opened)))
            recent.clear()

    ranks = {index: rank for rank, index in enumerate(states)}
    return [
        Turn(
            span.start, span.end, states[span.message_index],
            steps_to_terminal=len(states) - 1 - ranks[span.message_index],
            is_initial=ranks[span.message_index] == 0,
        )
        for span in segments
    ]


@dataclass
class Metrics(StepMetrics):
    gigpo_gamma: float = 0.95
    gigpo_skip_initial: bool = False
    gigpo_step_weight: float = 1.0
    gigpo_post_first_turns: int = 0
    gigpo_matched_post_first_turns: int = 0
    gigpo_nonzero_post_first_turns: int = 0
    gigpo_cross_trajectory_nonzero_turns: int = 0
    gigpo_no_signal_groups: int = 0


@dataclass
class Advantages:
    tokens: list[list[float]]
    keep: list[bool]
    post_first_turns: int
    matched_post_first_turns: int
    nonzero_post_first_turns: int
    no_signal_groups: int
    cross_trajectory_nonzero_turns: int


def _centre(values: list[float]) -> list[float]:
    if max(values) - min(values) < _SIGNAL_FLOOR:
        return [0.0] * len(values)
    mean = math.fsum(values) / len(values)
    return [value - mean for value in values]


def estimate(batch, config: Config) -> Advantages:
    """Group by task, then by anchor within that task, with mean subtraction."""
    task_groups: dict[str, list[int]] = defaultdict(list)
    anchor_groups: dict[tuple[str, Anchor], list[tuple[int, Turn, float]]] = defaultdict(list)
    tokens = [[0.0] * len(sample) for sample in batch.samples]
    episode = [0.0] * len(batch.samples)
    for index, sample in enumerate(batch.samples):
        task_groups[sample.task_id].append(index)
        covered = sum(sum(sample.mask[turn.start:turn.end]) for turn in sample.turns)
        if covered != sum(sample.mask):
            raise ValueError("GiGPO 步骤范围与 assistant loss mask 不对齐")
        for turn in sample.turns:
            if any(sample.mask[turn.start:turn.end]):
                future = config.gamma ** turn.steps_to_terminal * sample.reward
                anchor_groups[sample.task_id, turn.anchor].append((index, turn, future))

    for members in task_groups.values():
        for index, value in zip(members, _centre([batch.samples[i].reward for i in members])):
            episode[index] = value

    post_first = matched = nonzero = cross_nonzero = 0
    active_tasks: set[str] = set()
    for (task_id, _), group in anchor_groups.items():
        cross_trajectory = len({i for i, _, _ in group}) > 1
        local = _centre([future for _, _, future in group])
        for (index, turn, _), value in zip(group, local):
            if not turn.is_initial:
                post_first += 1
                matched += len(group) > 1
                nonzero += abs(value) >= _SIGNAL_FLOOR
                cross_nonzero += cross_trajectory and abs(value) >= _SIGNAL_FLOOR
            elif config.skip_initial:
                value = 0.0
            combined = episode[index] + config.step_weight * value
            if abs(combined) >= _SIGNAL_FLOOR:
                active_tasks.add(task_id)
                for position in range(turn.start, turn.end):
                    if batch.samples[index].mask[position]:
                        tokens[index][position] = combined

    # Keep all trainable members of a task with signal, just like GRPO. An
    # equal-reward task can still have step signal if successful paths finish
    # at different distances from the same anchor.
    keep = [sample.task_id in active_tasks for sample in batch.samples]
    return Advantages(tokens, keep, post_first, matched, nonzero,
                      len(task_groups) - len(active_tasks), cross_nonzero)


def token_loss(logits, input_ids, mask, advantages, logp_old, ref_logp, config, positions=None):
    """Existing clipped policy/KL objective with a token-aligned advantage."""
    import torch
    from rl.train import grpo

    if positions is None:
        targets = slice(1, None)
        logp = grpo.token_logprobs(logits, input_ids)[:, targets].float()
        if ref_logp is not None:
            ref_logp = ref_logp[:, targets]
    else:
        targets = positions + 1
        logp = grpo.selected_logprobs(logits, input_ids, positions)

    weights = mask[:, targets].float()
    ratio = (logp - logp_old[:, targets]).exp()
    advantage = advantages[:, targets]
    low, high = 1 - config.clip_eps, 1 + config.clip_eps
    policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(low, high) * advantage)
    count = weights.sum().clamp(min=1)
    loss = (policy_loss * weights).sum() / count
    stats = {
        "clip_fraction": ((((ratio < low) | (ratio > high)).float() * weights).sum() / count).detach(),
        "mean_ratio": ((ratio * weights).sum() / count).detach(),
    }
    if ref_logp is not None:
        diff = ref_logp - logp
        kl = ((diff.exp() - diff - 1) * weights).sum() / count
        loss = loss + config.kl_coef * kl
        stats["kl"] = kl.detach()
    stats["loss"] = loss.detach()
    return loss, stats
