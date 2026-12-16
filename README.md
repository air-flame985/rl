# PolyMe RL

Standalone Deep Research Agentic RL environment . It
trains a Qwen policy to solve multi-hop HotpotQA questions by searching a frozen
66,581-paragraph corpus, opening evidence, and submitting a cited answer.

The repository contains the RL pipeline plus the minimal Harness runtime it
depends on. The original website, social features, feeds, and admin UI are not
part of this repository.

## What is included

- Frozen HotpotQA train/dev/test splits and leakage verdicts.
- Deterministic handwritten BM25 retrieval.
- Rejection-sampling SFT cold start.
- Multi-turn rollout with token-exact `logp_old` capture.
- Exact-match, grounding, and anti-gaming verifiers.
- Token-normalized clipped GRPO with KL regularization and LoRA hot swapping.
- A dependency-free live training dashboard.

The full methodology is documented in [rl/README.md](rl/README.md). Historical
Qwen3-8B experiment summaries are in [docs/experiments](docs/experiments).

## Layout

```text
rl/                 corpus, tasks, rollout, verifiers, SFT/GRPO, dashboard
backend/harness/    append-only agent runtime and corpus tools
backend/core/       configuration and provider plumbing required by Harness
backend/models/     Harness persistence model dependencies
constraints/        captured CPU/GPU dependency environments
docs/experiments/   published evaluation summaries and manifests
```

## Setup

Use Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Build the reproducible corpus and index:

```bash
python -m rl.cli corpus hotpot --split validation
python -m rl.cli corpus index
python -m rl.cli corpus verify
```

For GPU training, additionally install:

```bash
pip install -r rl/requirements-trainer.txt
```

## Live dashboard

The trainer appends one JSON object per rollout round, including its optimizer update count. Start the dashboard in
a second terminal:

```bash
python -m rl.dashboard.server \
  --metrics rl/data/metrics/grpo.jsonl \
  --port 7860
```

Open <http://127.0.0.1:7860>. The page refreshes every five seconds and shows:

- train mean reward and pass@1;
- fixed dev pass@1 on evaluation steps;
- loss, KL, entropy, clip fraction, and gradient norm;
- format validity, give-up and verifier-void rates;
- active, hard and easy question counts, replay and reactivation totals, and rollout/training time;
- recent checkpoints and optimizer steps.

No Node build and no charting service are required. The dashboard is a small
standard-library HTTP server over the append-only JSONL file, so completed runs
remain replayable offline.

## Training

For Qwen3-8B on a single node with four 40 GB A100s, see the
[GiGPO launch and ablation guide](rl/GIGPO.md). The trainer defaults to GRPO.
Use `--adv-estimator gigpo` to enable turn-level credit assignment.

Collect and train the SFT cold start:

```bash
python -m rl.train.run_sft collect --split train -n 400 -G 4 \
  --model deepseek-chat --out rl/data/sft/teacher.jsonl

python -m rl.train.run_sft train \
  --trajectories rl/data/sft/teacher.jsonl \
  --base Qwen/Qwen3-8B \
  --out rl/data/adapters/sft
```

Start vLLM separately with runtime LoRA updates enabled, then run GRPO:

```bash
python -m rl.train.run_grpo \
  --base Qwen/Qwen3-8B \
  --adapter rl/data/adapters/sft \
  --steps 500 -G 8 --questions-per-step 8 \
  --metrics rl/data/metrics/grpo.jsonl
```

Run the offline delivery checks before a real GPU job:

```bash
python -m rl.checks.rl_check --offline
```

## Published adapters & datasets

ModelScope LoRA adapters (require the `Qwen/Qwen3-8B` base model):

- [Qwen3-8B SFT LoRA](https://www.modelscope.cn/models/ljrname/PolyMe-Qwen3-8B-SFT)
- [Qwen3-8B GRPO-500 LoRA](https://www.modelscope.cn/models/ljrname/PolyMe-Qwen3-8B-GRPO-500)
- [Qwen3-8B GiGPO-500 LoRA](https://www.modelscope.cn/models/ljrname/PolyMe-Qwen3-8B-GiGPO-500)

ModelScope datasets:

- [PolyMe-HotpotQA-Teacher](https://www.modelscope.cn/datasets/ljrname/PolyMe-HotpotQA-Teacher)
- [PolyMe-HotpotQA-Splits](https://www.modelscope.cn/datasets/ljrname/PolyMe-HotpotQA-Splits)
- [PolyMe-HotpotQA-SFT-Clean](https://www.modelscope.cn/datasets/ljrname/PolyMe-HotpotQA-SFT-Clean)

## License

Code is released under the MIT license. HotpotQA data is CC BY-SA 4.0; model
and tokenizer assets retain their respective licenses.
