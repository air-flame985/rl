"""Two alternating single-node checkpoints. Commit after all ranks finish."""
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
import shutil
import time

from rl.train import distributed
from rl.train.curriculum import QuestionStats


def prepare_resume(root, metrics):
    pointer = json.loads((root/"latest.json").read_text())
    folder = root/f"snapshot-{pointer['slot']}"
    data = json.loads((folder/"pool.json").read_text())
    saved = (folder/"metrics.jsonl").read_bytes()
    current = metrics.read_bytes()
    if (data["round"] != pointer["round"] or not current.startswith(saved)
            or len(saved.splitlines()) != data["round"]):
        raise ValueError("快照与训练记录不匹配，拒绝混写")
    for name in ["adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                 *(f"rank-{i}.pt" for i in range(data["world"]))]:
        if not (folder/name).stat().st_size:
            raise ValueError(f"空快照文件 {name}")
    if current != saved:
        shutil.copy2(metrics, root/f"interrupted-{time.time_ns()}.jsonl")
        tmp = root/"restore.tmp"
        tmp.write_bytes(saved)
        tmp.replace(metrics)
    (root/"published.json").write_text(json.dumps(dict(step=data["policy"], path=str(folder/"adapter"))))
    return folder


def pack_optimizer(optimizer):
    from torch.distributed.tensor import DTensor
    obj = optimizer.state_dict()
    # Avoid persisting the old process group or CUDA device ordinals.
    packed = {}
    for k, values in obj["state"].items():
        packed[k] = {key: (isinstance(v, DTensor),
                           v.to_local().cpu() if isinstance(v, DTensor) else v.cpu())
                     for key, v in values.items()}
    return dict(state=packed, param_groups=obj["param_groups"])


def restore_optimizer(optimizer, obj):
    from torch.distributed.tensor import DTensor
    for group, live in zip(obj["param_groups"], optimizer.param_groups, strict=True):
        for idx, param in zip(group["params"], live["params"], strict=True):
            values = obj["state"].get(idx, {})
            for key, (sharded, value) in values.items():
                if sharded:
                    if value.shape != param.to_local().shape:
                        raise ValueError("AdamW 分片形状不匹配")
                    value = DTensor.from_local(value.to(param.device), param.device_mesh,
                                               param.placements, shape=param.shape, stride=param.stride())
                values[key] = value
    optimizer.load_state_dict(obj)


class Snapshot:
    def __init__(self, args, accelerator):
        self.acc = accelerator
        self.rank = accelerator.process_index if accelerator else 0
        self.world = distributed.world_size()
        self.root = Path(args.adapter_root).resolve()
        self.metrics = Path(args.metrics)
        self.every = args.snapshot_every
        self.initial = Path(args.adapter).resolve()
        self.source = Path(args.resume_snapshot) if args.resume_snapshot else None
        self.data = json.loads((self.source/"pool.json").read_text()) if self.source else None
        self.name = f"policy-step-{self.data['policy'] if self.data else 0:06d}"

    def restore(self, state):
        import torch
        state.adapter = self.name
        if not self.data:
            return 0
        d = self.data
        pool = state.pool
        if (self.world != d["world"] or list(pool._stats) != list(d["questions"])
                or asdict(pool.config) != d["config"]):
            raise ValueError("训练卡数、题目或课程配置与快照不符")
        pool._stats = {k: QuestionStats(**v) for k, v in d["questions"].items()}
        pool.updates, pool._round = d["updates"], d["round"]
        pool._credit, pool._easy_slots = Fraction(d["credit"]), d["easy_slots"]
        pool.forced_probe = d["forced_probe"]
        state.eval_history = d["eval_history"]
        obj = torch.load(self.source/f"rank-{self.rank}.pt", map_location="cpu", weights_only=True)
        restore_optimizer(self.optimizer, obj["optimizer"])
        state.rng.setstate(obj["sampler"])
        torch.set_rng_state(obj["cpu"])
        if obj["cuda"] is not None:
            torch.cuda.set_rng_state(obj["cuda"])
        return d["round"]

    def save(self, state, step):
        import torch
        def reserve():
            self.root.mkdir(parents=True, exist_ok=True)
            latest = self.root/"latest.json"
            return 1-json.loads(latest.read_text())["slot"] if latest.exists() else 0
        slot = distributed.from_main(self.acc, reserve)
        folder = self.root/f"snapshot-{slot}"
        folder.mkdir(exist_ok=True)
        torch.save(dict(optimizer=pack_optimizer(self.optimizer), sampler=state.rng.getstate(),
                        cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
                   folder/f"rank-{self.rank}.pt")
        if self.acc:
            self.acc.wait_for_everyone()

        def commit():
            pool = state.pool
            policy = int(state.adapter.rsplit("-", 1)[1])
            source = self.initial
            if policy:
                receipt = json.loads((self.root/"published.json").read_text())
                if receipt["step"] != policy:
                    raise ValueError("发布权重与快照轮次不一致")
                source = Path(receipt["path"])
            target = folder/"adapter"
            if source.resolve() != target.resolve():
                shutil.copytree(source, target, dirs_exist_ok=True)
            shutil.copy2(self.metrics, folder/"metrics.jsonl")
            data = dict(round=step, policy=policy, world=self.world, config=asdict(pool.config),
                        updates=pool.updates, credit=str(pool._credit), easy_slots=pool._easy_slots,
                        forced_probe=pool.forced_probe, eval_history=state.eval_history,
                        questions={k: asdict(v) for k, v in pool._stats.items()})
            (folder/"pool.json").write_text(json.dumps(data))
            temp = self.root/"latest.tmp"
            temp.write_text(json.dumps(dict(slot=slot, round=step)))
            temp.replace(self.root/"latest.json")
            print(f"训练快照已提交 · {step} · {folder}", flush=True)
        distributed.from_main(self.acc, commit)
