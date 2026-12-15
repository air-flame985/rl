"""Run with CUDA_VISIBLE_DEVICES='' torchrun --standalone --nproc-per-node=2 -m rl.checks.snapshot_check."""
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.tensor import distribute_tensor, Shard, init_device_mesh

from rl.train.training_snapshot import Snapshot, prepare_resume
from rl.train.curriculum import CurriculumPool
from rl.train.distributed import from_main


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    acc = SimpleNamespace(process_index=rank, is_main_process=rank == 0, wait_for_everyone=dist.barrier)
    mesh = init_device_mesh("cpu", (2,))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(from_main(acc, lambda: tmp))
        args = SimpleNamespace(adapter_root=root, adapter=root/"initial", snapshot_every=10,
                               metrics=root/"log", resume_snapshot=None)
        if not rank:
            args.adapter.mkdir()
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                (args.adapter/name).write_text("test")
            args.metrics.write_text('{"step":0}\n')
        param = torch.nn.Parameter(distribute_tensor(torch.ones(8, 4), mesh, [Shard(0)]))
        def update(opt):
            opt.zero_grad()
            param.square().sum().backward()
            opt.step()
        def fresh():
            return SimpleNamespace(pool=CurriculumPool(list("abcdefgh")), rng=random.Random(42), eval_history=[])
        snap = Snapshot(args, acc)
        snap.optimizer = torch.optim.AdamW([param])
        state = fresh()
        snap.restore(state)
        update(snap.optimizer)
        state.pool.sample(4, state.rng)
        state.pool.observe_group("a", [False]*8, expected=8, has_signal=False)
        state.pool.updates = 1
        snap.save(state, 1)
        before = param.detach().clone()
        update(snap.optimizer)
        expected = param.to_local().detach().clone()
        with torch.no_grad():
            param.copy_(before)
        if not rank:
            with args.metrics.open("a") as f:
                f.write('{"step":1}\n')
        args.resume_snapshot = from_main(acc, lambda: prepare_resume(root, args.metrics))
        restored = Snapshot(args, acc)
        restored.optimizer = torch.optim.AdamW([param])
        other = fresh()
        assert restored.restore(other) == 1
        assert vars(other.pool) == vars(state.pool)
        assert other.pool.sample(4, other.rng) == state.pool.sample(4, state.rng)
        update(restored.optimizer)
        assert torch.equal(expected, param.to_local())
        assert len(args.metrics.read_text().splitlines()) == 1
        print("PASS rank", rank)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
