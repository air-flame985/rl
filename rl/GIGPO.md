# GiGPO 对照实验

在现有 Agentic RL 训练入口上用 `--adv-estimator gigpo` 选择 GiGPO。此版本的**轨迹级和步骤级 advantage 都只减组均值，分母固定为 1**。不传参数时，入口继续走原 GRPO 的组内标准差归一化与 loss。

## 单机 4 × A100 40 GB

以 Qwen3-8B 和同基座 SFT LoRA 为例。Linux 下在独立仓库根目录执行。以下是保守起点，尚未在目标 GPU 上实测。训练用 0、1 号卡做 FSDP2，推理用 2、3 号卡做 vLLM TP=2。启动两个终端时激活同一个 Python 3.11 或 3.12 环境。

### 准备

```bash
pip install -r rl/requirements.txt -r rl/requirements-trainer.txt
export HF_HOME="$PWD/rl/data/models/huggingface"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
python -m rl.cli setup --model Qwen/Qwen3-8B
python -m rl.checks.curriculum_check
python -m rl.checks.gigpo_check
python -m rl.checks.rl_check --offline
```

仓库只带语料清单。setup 会重建语料和索引、核对哈希并预取分词器。全量自检也用 Qwen2.5 分词器，第一次运行时需要能从 Hub 获取或已缓存。训练还需要本地 SFT adapter，可以自行训练，或者把[公开的 Qwen3-8B SFT LoRA](https://www.modelscope.cn/models/ljrname/PolyMe-Qwen3-8B-SFT)下载到下方目录。确认 `adapter_config.json` 和权重在该目录内，LoRA rank 不超过 32。

### 运行

```bash
# 终端 A，保持服务运行
bash rl/a100_4x40.sh serve

# 终端 B，先检查链路，再做 20 轮短跑
export ADAPTER="$PWD/rl/data/adapters/sft-qwen3"
bash rl/a100_4x40.sh smoke smoke01
bash rl/a100_4x40.sh pilot pilot01

# 可选的终端 C
python -m rl.dashboard.server --metrics rl/data/metrics/pilot01.jsonl --port 7860
```

冒烟使用 2 题 × 2 次采样。若奖励碰巧没有差异，可能没有更新。此时还没验证反向传播和热加载，需要在短跑中确认。脚本拒绝覆盖同名记录，复跑请换名字。两次运行都从指定 SFT 启动。模型用本地路径时，两边设置同一个 `BASE`，目录名不含 Qwen3 时训练命令追加 `--template-family qwen3`。

短跑和正式训练默认每轮 4 题 × 8 条，全局 batch 32，每张训练卡 micro-batch 1，并发 16，单次生成上限 1024，top-p 1，学习率 1e-6，KL 系数 0.02。保留整题组计算优势，再分到各训练进程。有效 token 在全局归一化，尾批缺样的进程用零权重同步。每轮最多一次更新，避免同轮后续小批次继续使用已更新前的策略数据。vLLM 上下文 16384，训练端仍会过滤超过 8192 token 的完整轨迹。

### 验证回放

[题池规则和指标](README.md#在线难度课程与困难题回放) 默认启用。标准 20 轮短跑最多更新 20 次，通常不会触发 30 次更新的首次冷却。单独测试回放时可以缩短等待，正式实验保留默认值。

```bash
bash rl/a100_4x40.sh pilot replay-check --replay-cooldown 3 --replay-max-cooldown 12
```

先确认出现 `curriculum_new_hard`，随后观察 `curriculum_hard_due`、`replay_questions`、`replay_reactivated` 和 `replay_failed`。没有完整的全错组时不会触发难题回放。做关闭难题回放的对照时可追加 `--replay-ratio 0`，简单题复查仍保留。

### 短跑通过的判断

- 查看 `rl/data/metrics/pilot01.jsonl`。至少有一行 `optimizer_steps=1`、梯度范数非零且有限，出现新 `adapter`，下一轮采样和 dev 评测能完成。记录两张训练卡的显存峰值，观察长轨迹。
- 对比 `rollout_samples → usable_samples → packed_samples`。前一段下降看服务与工具错误，后一段下降看长度和采样 token 对齐。工具参数重新序列化可能改变 token，训练会过滤错位轨迹。过滤过多会改变题组分布，先查原因。
- 先累加非首轮统计再求比值。重点看 `sum(gigpo_cross_trajectory_nonzero_turns) / sum(gigpo_post_first_turns)`。分母为零时没有可分析的后续决策。若比值接近零，先检查同题检索结果、已打开文档集合和组内奖励差异。只有终局分的版本无法给全错组产生信号。
- 每行是一次采样轮。优化指标按训练 token 加权，grad_norm 取该轮最大值。固定 dev 评测将异常轨迹计入分母，另记 `eval_errors`。训练集的 pass@1 仍只统计成功执行的轨迹。

### 对照实验

短跑通过再启动正式实验。以下命令按需要逐个运行，默认每组 500 轮。先对比前两组，随后分离标准差归一化、首轮加权和折扣的影响。

```bash
bash rl/a100_4x40.sh train centered01 --gigpo-step-weight 0
bash rl/a100_4x40.sh train gigpo01
bash rl/a100_4x40.sh train grpo01 --adv-estimator grpo
bash rl/a100_4x40.sh train later01 --gigpo-skip-initial
bash rl/a100_4x40.sh train gamma01 --gigpo-gamma 1
```

`--gigpo-skip-initial` 仅在首轮令步骤项为零。没有后续锚点匹配时，首轮仍能带来差异。尤其是 γ=1、w=1 时，初始状态共享且奖励有差异，首轮总优势等于轨迹优势的两倍。相同终局分下，γ<1 还可能鼓励较短路径。用 dev 选择设置，比较答对率、格式、引用、放弃率和工具调用数，test 留到最终评估。固定起点和预算，记录实际更新数与训练 token 数。`--seed` 控制题目抽样，不能保证 vLLM 逐 token 可复现。每次更新会保存一份 LoRA 和分词器，长跑前按短跑产物估算磁盘需求。

## 直接调用训练入口

先照 [GPU 快速上手](GPU_QUICKSTART.md) 构建语料、准备 SFT adapter，并启动允许运行时 LoRA 更新的 vLLM。两个实验使用相同基座和 SFT adapter，依次运行。以下以 Qwen2.5 为例，实际命令中的基座必须与 SFT adapter 一致。

```bash
# 原基线
python -m rl.train.run_grpo --base Qwen/Qwen2.5-1.5B-Instruct \
    --adapter rl/data/adapters/sft --steps 500 -G 8 --questions-per-step 8

# GiGPO 对照
python -m rl.train.run_grpo --adv-estimator gigpo \
    --base Qwen/Qwen2.5-1.5B-Instruct --adapter rl/data/adapters/sft \
    --steps 500 -G 8 --questions-per-step 8 \
    --gigpo-gamma 0.95 --gigpo-step-weight 1.0
```

GiGPO 默认把权重和训练指标分别写到 `rl/data/adapters/gigpo/` 和
`rl/data/metrics/gigpo.jsonl`。复跑时可用 `--adapter-root` 和
`--metrics` 指定新位置。用 `--smoke` 可跑 1 轮、2 题、每题 2 条的 GPU
冒烟检查。若整轮 advantage 都为 0，训练会跳过这轮权重更新。

## Advantage 如何计算

1. rollout 照常使用深研场现有语料、工具与 verifier。轨迹结束后获得标量
   `R = trajectory.reward["total"]`。
2. 同题轨迹先计算轨迹级 advantage。$A^E_i = R_i - \operatorname{mean}_{j\in q} R_j$。
3. 同题中处于同一锚点的动作组成步骤组。锚点记录当前动作**之前**的上一组工具观测、
   以及至今成功打开的段落 ID。对返回结果完全相同的搜索，只忽略输出里回显的 query，
   保留结果顺序与内容。不同题的状态分别分组，初始回合也有自己的锚点。
4. 从回合 $t$ 往后，按剩余 assistant 回合数折扣终局分。
   $G_{i,t}=\gamma^{T_i-t}R_i$。步骤级 advantage 用
   $A^S_{i,t}=G_{i,t}-\operatorname{mean}_{(j,u)\in\text{锚点组}}G_{j,u}$。
   单样本或同回报的锚点组贡献 0。两个平均值都不除以标准差。
5. 把 $A^E_i + wA^S_{i,t}$ 写到该回合的可训练 assistant token 上，沿用裁剪、
   KL 和有效 token 总数归一化。用户输入、工具输出以及 padding 保持 mask 为 0。
   以合成 advantage 判定是否有训练信号。终局分相同且大于 0 的轨迹，
   如果从同一状态到终局的步数不同，仍然可能有步骤级信号。

例如两条最终得分同为 `1.15` 的轨迹在同一锚点分别距终局 2 步和 6 步，
`γ=0.95` 时折扣回报约为 `1.038` 和 `0.845`，该锚点的步骤级 advantage 约为
`+0.096` 和 `-0.096`。轨迹级 advantage 均为 0。

参考 [GiGPO 论文 §4 和附录 E](https://arxiv.org/html/2505.10978v3#S4)。
论文的检索问答实验使用了标准差归一化和文本相似度匹配。
本项目的对照使用不除标准差的估计与基于冻结语料观测的锚点。

## 如何对照

- 主实验比较原 GRPO 和不除标准差的 GiGPO。固定 SFT 起点、题目切分、随机种子、
  rollout 预算、终局奖励和现有有效 token 归约。
- 若要单独测「加入步骤信号」的贡献，可比较 GiGPO 的 `--gigpo-step-weight 0`
  与 `1`。权重为 0 时只剩**不除标准差**的轨迹级项，仍与原 GRPO 的估计有差别。
- 若要单独测折扣，固定其余参数并比较 `--gigpo-gamma 0.95` 与 `1.0`。
  gamma 越小，组内比较就越偏向更早拿到相同终局分的轨迹。

训练日志保留答对率、引用 F1、平均工具调用次数等指标，并添加 GiGPO 专用字段。

| GiGPO 字段 | 含义 |
|---|---|
| `gigpo_skip_initial` | 是否关闭首轮步骤项 |
| `gigpo_cross_trajectory_nonzero_turns` | 非首轮且步骤优势非零、锚点组包含至少两条不同轨迹的回合数，乘权重前统计 |
| `gigpo_gamma` / `gigpo_step_weight` | 本轮使用的折扣和步骤权重 |
| `gigpo_post_first_turns` | 首轮之后的可训练回合数 |
| `gigpo_matched_post_first_turns` | 其中锚点组至少有两个可训练回合的数量 |
| `gigpo_nonzero_post_first_turns` | 其中有非零步骤级 advantage 的数量，乘权重之前 |
| `gigpo_no_signal_groups` | 可打包但所有回合的合成 advantage 为零的题目数 |

用匹配回合数和非零回合数分别除以 `gigpo_post_first_turns`，即可看首轮之后的
锚点覆盖率和有效步骤信号覆盖率。最终效果用冻结评测切分比较，至少同时观察答对率与
引用 F1，便于识别模型是否靠减少检索换来了更短的轨迹。

## 离线自检

```bash
python -m rl.checks.gigpo_check
```

自检使用合成轨迹覆盖锚点、折扣、双层均值中心化、mask 以及原 GRPO 默认分支。
安装 CPU 版 PyTorch 后还会验证裁剪 loss、token 对齐、稀疏与完整 logits 路径和一次
实际优化更新。自检无需 GPU、模型权重、vLLM 或外部 API。
