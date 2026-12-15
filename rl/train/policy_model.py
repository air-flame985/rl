"""The trainable policy: a base model plus a LoRA adapter, and one optimiser step.

This is the GPU half of training — the three `TrainHooks` methods `loop.py`
declares. Everything it touches (torch, transformers, peft) is imported lazily
so importing this module on a machine without them still works; only calling it
requires a card.

Two decisions here are the ones worth understanding.

KL uses the shared base, optionally with a separate frozen SFT adapter.

**Gradient accumulation is over tokens, not batches.** The loss divides by the
number of unmasked tokens in the batch, and batches here are ragged (1,800 to
3,300 tokens, 7-12% trainable). Averaging per-batch losses would weight a batch
of short trajectories the same as a batch of long ones, reintroducing exactly
the bias `grpo.masked_token_loss` avoids inside a batch. So accumulation sums
weighted losses and divides once, at the end.
"""
import logging
import math
import os
import inspect
from contextlib import contextmanager
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_LORA_R = 32
DEFAULT_LORA_ALPHA = 64
DEFAULT_LORA_DROPOUT = 0.0
# Attention + MLP projections. Attention-only LoRA is cheaper but consistently
# weaker at learning a new output *format*, which is much of what this task asks
# for (emitting well-formed tool calls).
DEFAULT_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    lora_dropout: float = DEFAULT_LORA_DROPOUT
    target_modules: tuple = DEFAULT_TARGET_MODULES
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    dtype: str = "bfloat16"
    device: str = "cuda"
    gradient_checkpointing: bool = True
    # Split each batch into micro-batches of this many sequences before the
    # forward pass. Sequences here are long; two 3k-token sequences with a
    # 150k-vocab logit tensor is already several GB.
    micro_batch_size: int = 1


@dataclass
class StepStats:
    loss: float = 0.0
    kl: float = 0.0
    entropy: float = 0.0
    clip_fraction: float = 0.0
    mean_ratio: float = 0.0
    grad_norm: float = 0.0
    trainable_tokens: int = 0
    skipped: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = {
            "loss": round(self.loss, 6),
            "kl": round(self.kl, 6),
            "entropy": round(self.entropy, 4),
            "clip_fraction": round(self.clip_fraction, 4),
            "mean_ratio": round(self.mean_ratio, 4),
            "grad_norm": round(self.grad_norm, 4),
            "trainable_tokens": self.trainable_tokens,
        }
        out.update(self.extra)
        return out


class PolicyModel:
    """A LoRA-wrapped causal LM with GRPO and SFT steps."""

    def __init__(self, config: ModelConfig | None = None, tokenizer=None,
                 accelerator=None, adapter: str = "", reference_adapter: str = ""):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM

        self.config = cfg = config or ModelConfig()
        self.torch = torch
        self.accelerator = accelerator
        self.device = str(accelerator.device) if accelerator else cfg.device

        dtype = getattr(torch, cfg.dtype)
        logger.info("[policy] loading %s (%s)", cfg.model_name, cfg.dtype)
        base = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, dtype=dtype, device_map=None,
        )
        self.sparse_logits = "logits_to_keep" in inspect.signature(base.forward).parameters
        if accelerator is not None:
            blocks = getattr(base, "_no_split_modules", None)
            if not blocks:
                raise RuntimeError("模型没有声明可分片的 Transformer 层，不能安全启用 FSDP2")
            accelerator.state.fsdp_plugin.transformer_cls_names_to_wrap = list(blocks)
        base.config.use_cache = False          # incompatible with checkpointing
        if cfg.gradient_checkpointing:
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()

        lora_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.target_modules),
            task_type="CAUSAL_LM",
            bias="none",
        )
        self.model = (PeftModel.from_pretrained(base, adapter, is_trainable=True)
                      if adapter else get_peft_model(base, lora_config))
        self.reference_adapter = reference_adapter
        if reference_adapter:
            self.model.load_adapter(reference_adapter, "sft_ref", is_trainable=False)
            self.model.set_adapter("default")
            if any(p.requires_grad for n, p in self.model.named_parameters() if ".sft_ref." in n):
                raise RuntimeError("SFT reference must stay frozen")
        if accelerator is None:
            self.model.to(cfg.device)
        if accelerator is None or accelerator.is_main_process:
            self.model.print_trainable_parameters()

        self.tokenizer = tokenizer
        if self.tokenizer is None:
            from rl.env import template
            self.tokenizer = template.tokenizer()
        self.pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
        )
        if accelerator is not None:
            self.model, self.optimizer = accelerator.prepare(self.model, self.optimizer)

    # ── forward helpers ───────────────────────────────────────────
    def _logits(self, input_ids, attention_mask, positions=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if positions is not None and self.sparse_logits:
            kwargs["logits_to_keep"] = positions
        return self.model(**kwargs).logits

    @contextmanager
    def _reference_policy(self):
        raw = self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
        if not self.reference_adapter:
            with raw.disable_adapter():
                yield
            return
        try:
            raw.set_adapter("sft_ref", inference_mode=True)
            yield
        finally:
            raw.set_adapter("default")

    def _reference_logprobs(self, input_ids, attention_mask, positions=None):
        """Token-aligned log-probs from the frozen reference."""
        from rl.train import grpo

        with self.torch.no_grad(), self._reference_policy():
            logits = self._logits(input_ids, attention_mask, positions)
            if positions is not None and self.sparse_logits:
                return grpo.selected_logprobs(logits, input_ids, positions)
            return grpo.token_logprobs(logits, input_ids)

    def _sampler_logprobs(self, input_ids, attention_mask, recorded, positions=None):
        """`logp_old`: the recorded values when available, else a frozen pass.

        Recorded values come from the rollout and are the correct thing — see
        `grpo.masked_token_loss`. The fallback exists for trajectories collected
        before log-probs were captured (or by the eval adapter, which does not
        capture them); it makes the ratio exactly 1 for those, so they behave
        like a first on-policy step rather than producing a garbage ratio.
        """
        if recorded is not None:
            return recorded
        with self.torch.no_grad():
            from rl.train import grpo
            logits = self._logits(input_ids, attention_mask, positions)
            if positions is not None and self.sparse_logits:
                values = grpo.selected_logprobs(logits, input_ids, positions)
                out = self.torch.zeros_like(input_ids, dtype=values.dtype)
                out[:, positions + 1] = values
                return out
            return grpo.token_logprobs(logits, input_ids)

    # ── the GRPO step ─────────────────────────────────────────────
    def grpo_step(self, batch, advantages: list[float], keep: list[bool],
                  grpo_config=None) -> dict:
        """One optimiser step over `batch`. Returns metrics."""
        return self._policy_step(batch, advantages, keep, grpo_config)

    def gigpo_step(self, batch, advantages: list[list[float]], keep: list[bool],
                   grpo_config=None) -> dict:
        """Use the same optimiser and token reduction with step advantages."""
        return self._policy_step(batch, advantages, keep, grpo_config, per_token=True)

    def _policy_step(self, batch, advantages, keep, grpo_config, *, per_token=False) -> dict:
        import torch

        from rl.train import grpo
        if per_token:
            from rl.train import gigpo

        cfg = grpo_config or grpo.GRPOConfig()
        samples = [s for s, k in zip(batch.samples, keep) if k]
        kept_adv = [a for a, k in zip(advantages, keep) if k]
        stats = StepStats(skipped=len(batch.samples) - len(samples))
        if not samples:
            return stats.to_dict()

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        # Total trainable tokens across the whole step, so accumulation divides
        # once rather than averaging per-micro-batch. See the module docstring.
        total_tokens = sum(sum(s.mask[1:]) for s in samples) or 1
        accumulated = {"loss": 0.0, "kl": 0.0, "entropy": 0.0,
                       "clip": 0.0, "ratio": 0.0}

        from rl.train.distributed import local_microbatches
        world = self.accelerator.num_processes if self.accelerator else 1
        rank = self.accelerator.process_index if self.accelerator else 0
        step = self.config.micro_batch_size
        # All ranks must agree on the extra forward for offline fixtures.
        has_old = [bool(s.logp_old) for s in samples]
        if any(has_old) and not all(has_old):
            raise ValueError("不能混用带有和缺失 logp_old 的轨迹")
        for indices, padding in local_microbatches(len(samples), step, rank, world):
            chunk = [samples[i] for i in indices]
            chunk_adv = [kept_adv[i] for i in indices]
            ids, mask, logp_recorded = self._to_tensors(chunk)
            attention = (ids != self.pad_token_id).long()
            if per_token:
                if any(len(values) != len(sample) for values, sample in zip(chunk_adv, chunk)):
                    raise ValueError("GiGPO advantage 与 token 序列长度不匹配")
                chunk_adv = [values + [0.0] * (ids.size(1) - len(values)) for values in chunk_adv]
            adv = torch.tensor(chunk_adv, dtype=torch.float, device=ids.device)
            positions = grpo.selected_positions(mask) if self.sparse_logits else None

            logp_old = self._sampler_logprobs(
                ids, attention, logp_recorded if has_old[0] else None, positions)
            ref_logp = self._reference_logprobs(ids, attention, positions) if cfg.kl_coef else None

            logits = self._logits(ids, attention, positions)
            if per_token:
                loss, micro = gigpo.token_loss(
                    logits, ids, mask, adv, logp_old, ref_logp, cfg, positions)
            elif positions is not None:
                loss, micro = grpo.selected_token_loss(
                    logits, ids, mask, positions, adv, logp_old, ref_logp, cfg)
            else:
                loss, micro = grpo.masked_token_loss(
                    logits, ids, mask, adv, logp_old, ref_logp, cfg)

            # Re-weight: `masked_token_loss` divided by *this* micro-batch's
            # tokens, but the step's denominator is every token in the step.
            # FSDP averages rank gradients. The denominator already covers
            # every rank, so compensate once here, never in logged metrics.
            micro_tokens = 0 if padding else sum(sum(s.mask[1:]) for s in chunk)
            share = micro_tokens / total_tokens
            weighted_loss = loss * (world * share)
            if self.accelerator:
                self.accelerator.backward(weighted_loss)
            else:
                weighted_loss.backward()

            accumulated["loss"] += float(micro["loss"]) * share
            accumulated["kl"] += float(micro.get("kl", 0.0)) * share
            accumulated["clip"] += float(micro["clip_fraction"]) * share
            accumulated["ratio"] += float(micro["mean_ratio"]) * share
            entropy = (grpo.selected_entropy(logits.detach(), mask[:, positions + 1])
                       if positions is not None else grpo.entropy(logits.detach(), mask))
            accumulated["entropy"] += float(entropy) * share

            del logits, loss

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        grad_norm = (self.accelerator.clip_grad_norm_(trainable, self.config.max_grad_norm)
                     if self.accelerator else
                     torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm))
        if not math.isfinite(float(grad_norm)):
            raise FloatingPointError("梯度范数非有限，停止更新和发布 adapter")
        self.optimizer.step()

        if world > 1:
            values = torch.tensor(list(accumulated.values()), dtype=torch.float64, device=self.device)
            totals = self.accelerator.reduce(values, reduction="sum")
            accumulated = dict(zip(accumulated, totals.tolist()))
        stats.loss = accumulated["loss"]
        stats.kl = accumulated["kl"]
        stats.entropy = accumulated["entropy"]
        stats.clip_fraction = accumulated["clip"]
        stats.mean_ratio = accumulated["ratio"]
        stats.grad_norm = float(grad_norm)
        stats.trainable_tokens = int(total_tokens)
        return stats.to_dict()

    # ── the SFT step ──────────────────────────────────────────────
    def sft_step(self, samples) -> dict:
        """One optimiser step of masked cross-entropy over `samples`."""
        import torch

        from rl.train import grpo

        stats = StepStats()
        if not samples:
            return stats.to_dict()

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_tokens = sum(sum(s.mask[1:]) for s in samples) or 1
        accumulated = 0.0

        from rl.train.distributed import local_microbatches
        world = self.accelerator.num_processes if self.accelerator else 1
        rank = self.accelerator.process_index if self.accelerator else 0
        step = self.config.micro_batch_size
        for indices, padding in local_microbatches(len(samples), step, rank, world):
            chunk = [samples[i] for i in indices]
            ids, mask, _ = self._to_tensors(chunk)
            attention = (ids != self.pad_token_id).long()
            positions = grpo.selected_positions(mask) if self.sparse_logits else None
            logits = self._logits(ids, attention, positions)
            loss = (grpo.selected_cross_entropy(logits, ids, mask, positions)
                    if positions is not None else grpo.masked_cross_entropy(logits, ids, mask))

            micro_tokens = 0 if padding else sum(sum(s.mask[1:]) for s in chunk)
            weighted_loss = loss * (world * micro_tokens / total_tokens)
            if self.accelerator:
                self.accelerator.backward(weighted_loss)
            else:
                weighted_loss.backward()
            accumulated += float(loss.detach()) * (micro_tokens / total_tokens)
            del logits, loss

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        grad_norm = (self.accelerator.clip_grad_norm_(trainable, self.config.max_grad_norm)
                     if self.accelerator else
                     torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm))
        if not math.isfinite(float(grad_norm)):
            raise FloatingPointError("SFT 梯度范数非有限，停止更新")
        self.optimizer.step()

        if world > 1:
            accumulated = self.accelerator.reduce(
                torch.tensor(accumulated, device=self.device), reduction="sum").item()
        stats.loss = accumulated
        stats.grad_norm = float(grad_norm)
        stats.trainable_tokens = int(total_tokens)
        return stats.to_dict()

    # ── plumbing ──────────────────────────────────────────────────
    def _to_tensors(self, samples):
        """Pad a list of `pack.Sample` into (ids, mask, logp_old)."""
        import torch

        width = max(len(s) for s in samples)
        ids, masks, logps = [], [], []
        for sample in samples:
            pad = width - len(sample)
            ids.append(sample.token_ids + [self.pad_token_id] * pad)
            masks.append(sample.mask + [0] * pad)
            recorded = sample.logp_old or [0.0] * len(sample)
            logps.append(recorded + [0.0] * (width - len(recorded)))

        device = self.device
        return (
            torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(masks, dtype=torch.long, device=device),
            torch.tensor(logps, dtype=torch.float, device=device),
        )

    def save_adapter(self, path: str) -> str:
        if self.accelerator is None:
            os.makedirs(path, exist_ok=True)
            self.model.save_pretrained(path, selected_adapters=["default"])
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(path)
            return path

        # Only LoRA tensors are gathered. Gathering a FULL_STATE_DICT of an 8B
        # base at every rollout boundary would defeat the memory saving.
        raw = self.accelerator.unwrap_model(self.model)
        adapter_state = {}
        with self.torch.no_grad():
            for name, param in raw.named_parameters():
                if "lora_" not in name or ".sft_ref." in name:
                    continue
                full = param.full_tensor() if hasattr(param, "full_tensor") else param
                if self.accelerator.is_main_process:
                    adapter_state[name] = full.detach().cpu().contiguous()
        def write_adapter():
            if not adapter_state:
                raise RuntimeError("FSDP2 未汇集到 LoRA 参数，拒绝发布空 adapter")
            os.makedirs(path, exist_ok=True)
            raw.save_pretrained(path, state_dict=adapter_state, selected_adapters=["default"])
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(path)

        from rl.train.distributed import from_main
        from_main(self.accelerator, write_adapter)
        self.accelerator.wait_for_everyone()
        return path
