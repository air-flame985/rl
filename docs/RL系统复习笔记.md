# RL 系统复习笔记

这份笔记回答一个中心问题：**一个 HotpotQA 问题进入系统后，模型如何检索、得到奖励，并通过 GRPO 更新；训练完成后，同一个问题在推理侧又如何运行？**

文中的数字、默认参数和公式来自当前仓库代码。为了帮助理解而编写的轨迹会明确标成“示意例子”，不要把它当作历史训练日志。

这个项目的 RL 不是“给一个问题直接生成答案再打分”，而是把模型放进一个最多 12 步的检索环境中，训练它学会：

> 分解问题 → 搜索语料 → 打开证据 → 多跳推理 → 引用证据 → 提交精确答案

---

## 1. 先用一张图建立整体认识

```text
HotpotQA validation/distractor：7,405 道题，每题附 10 个段落
        │
        ├─ 所有题目的段落按标题去重 ──> 66,581 段冻结语料 ──> BM25 索引
        │
        ├─ 闭卷泄漏过滤 + 覆盖一致性过滤
        │       └─> 2,824 道题：train 1,908 / dev 457 / test 459
        │
        ├─ 教师模型走真实工具环境 ──> 成功轨迹 ──> rejection-sampling SFT
        │
        └─ SFT 模型进入 GRPO
                ├─ 同一题采样 G 条 rollout
                ├─ verifier 为每条轨迹打标量 reward
                ├─ 组内 reward 标准化成 advantage
                ├─ 只训练 assistant 生成的 token
                └─ 保存并热插拔新 LoRA，下一步继续 on-policy rollout
```

项目不是普通的“给问题直接生成答案”。它训练的是一个会反复执行以下动作的检索 Agent：

1. `corpus_search`：从 66,581 段中检索候选；
2. `corpus_open`：打开候选段落读取完整内容；
3. `corpus_answer`：提交答案和引用，结束这一题。

---

## 2. 数据：7,405 道题为什么会变成 66,581 个段落

### 2.1 题目数和语料段落数不是同一个概念

HotpotQA distractor validation split 有 7,405 道题。每题原始上下文包含 10 个维基段落：

- 2 个真正支撑答案的 gold 段落；
- 8 个专门挑选出来、容易混淆的 distractor 段落。

如果简单相乘，会得到 74,050 次“段落出现”。但同一个维基词条可能出现在多道题中，因此代码按词条标题去重：

```text
7,405 × 10 = 74,050 次段落出现
              ↓ 按 title 去重
           66,581 个唯一段落
```

所以这里不是从 7,405 道题“生成”了 66,581 个新段落，而是把所有题随附的 10 段上下文合并成一个全局语料库，再去重。

训练和评测时，模型不会直接拿到某题原配的 10 段。它只拿到问题，必须从整个 66,581 段语料中检索。这使任务从“在十选二里找证据”变成真正的开放域多跳检索。

```mermaid
flowchart LR
    A["HotpotQA validation<br/>7,405 题"] --> B["10 段/题<br/>2 gold + 8 distractor"]
    B --> C["跨题按标题去重<br/>66,581 个维基段落"]
    C --> D["冻结语料<br/>记录 SHA-256"]
    D --> E["手写 BM25 索引"]
    A --> F["闭卷泄漏检测"]
    F --> G["deepseek-chat"]
    F --> H["deepseek-v4-flash"]
    G --> I["泄漏集合取并集"]
    H --> I
    I --> J["丢弃泄漏题<br/>及覆盖不足题"]
    J --> K["保留 2,824 题"]
    K --> L["train 1,908"]
    K --> M["dev 457"]
    K --> N["test 459"]
```

代码位置：[`rl/corpus/hotpot.py`](../rl/corpus/hotpot.py)，语料清单：[`rl/data/corpus/manifest.json`](../rl/data/corpus/manifest.json)。

### 2.2 一道题实际长什么样

仓库中的一条训练题如下，字段经过缩进展示：

```json
{
  "task_id": "5a8ca7d4554299240d9c21b8",
  "question": "The telenova \"El Ardiente Secreto\" was based ona novel published under what pen name?",
  "answer": "\"Currer Bell\"",
  "qtype": "bridge",
  "level": "hard",
  "gold_doc_ids": ["491adda9ad93", "54453738366c"],
  "supporting": [
    ["491adda9ad93", 3],
    ["54453738366c", 1]
  ],
  "context_doc_ids": ["... 共 10 个编号 ..."],
  "one_query_solvable": false
}
```

模型只能看到 `question` 和系统定义的工具。`answer`、`gold_doc_ids`、`supporting` 是 verifier 使用的隐藏标注，不会塞进模型 prompt。

字段含义：

- `answer`：标准短答案；
- `qtype`：`bridge` 或 `comparison`；
- `gold_doc_ids`：两篇 gold 段落；
- `supporting`：人工标注的“段落编号 + 句子下标”；
- `context_doc_ids`：原题的 10 个上下文段落，只用于复现原始 distractor 设置；
- `one_query_solvable`：BM25 一次检索是否可能解决，只打标签，不直接删除。

### 2.3 两类多跳问题

桥接题的逻辑是：

```text
问题中的实体 A → 检索并阅读 A → 得到实体 B → 检索并阅读 B → 答案
```

比较题则是：

```text
检索实体 A → 读属性 A ┐
                       ├→ 比较 → 答案
检索实体 B → 读属性 B ┘
```

### 2.4 为什么还要删除 897 道“覆盖不全”的题

HotpotQA 的维基事实很可能已存在于大模型预训练数据中。如果一个模型闭卷就能答对，那么给它检索奖励只会鼓励背诵，而不是学习使用工具。

项目用 `deepseek-chat` 和 `deepseek-v4-flash` 两个闭卷过滤器检查泄漏。过滤结果如下：

```text
原始题目                  7,405
闭卷可答（泄漏）丢弃       3,684
没有被所有过滤器有效覆盖      897
最终保留                  2,824
```

“覆盖不全”不是指 BM25 找不到 gold，也不是指题目缺少两篇证据。它指的是：**某道题没有被两个泄漏过滤器都有效判定过。**

例如思考型模型可能把 token 预算耗完而没有返回正文，或者一次 sweep 因预算、限流提前结束。这时结果是“未知”，不能当成“模型不会”。若保留这些题，有的题经过两个模型复核，有的只经过一个，过滤强度不一致，最终指标会被弱过滤部分悄悄抬高。

因此 `--require-coverage` 只留下所有过滤器共同有效覆盖、且没有被任何一个判为泄漏的题。897 是为换取统一过滤强度而删除的数量。

### 2.5 train / dev / test 如何切分

最终 2,824 道题按 `qtype` 分层切分：

| split | 数量 | 用途 |
|---|---:|---|
| train | 1,908 | SFT/GRPO 训练池 |
| dev | 457 | 训练期间固定评估、调参 |
| test | 459 | 最终一次性报告泛化结果 |

所有题的 `level` 都是 `hard`，所以按 `level` 分层没有意义。代码真正维持的是 bridge/comparison 比例。每个 split 都写入 SHA-256，防止数据悄悄变化后仍拿旧结果比较。

代码位置：[`rl/tasks/split.py`](../rl/tasks/split.py)，冻结切分：[`rl/data/splits/`](../rl/data/splits/)。

### 2.6 什么被“冻结”，怎样避免不同环境的数据混用

这个任务的 reward 不只依赖问题和答案，也依赖模型当时能检索到什么、看到了怎样的提示词和模板。因此项目保存或校验多层指纹：

- 语料 manifest 记录文档数量和内容 SHA-256；
- train/dev/test 各自记录内容 SHA-256；
- 每条 trajectory 的 `EnvStamp` 记录语料 hash、语料数量、preset、最大步数和模型名称；
- system prompt 记录 SHA-256；
- 训练轨迹记录固定 chat template 的 SHA-256；
- 工具集合由明确的 `deepresearch` preset 固定，而不是使用会随代码扩展的通配符。

导出训练数据时，环境指纹不一致的轨迹会被拒绝混合。这样可以避免“表面上都是 HotpotQA，实际 system prompt、语料或模板已经不同”的数据悄悄进入同一轮训练。

---

## 3. 环境：system prompt、工具契约与 BM25

### 3.1 一个完整模型输入由什么组成

概念上，第一次生成前的输入是：

```text
system:
  深研场的完整规则：冻结语料、三种工具、桥接/比较题策略、
  最多 12 步、精确匹配、引用要求、禁止靠记忆猜答案……

tools:
  corpus_search 的 JSON Schema
  corpus_open 的 JSON Schema
  corpus_answer 的 JSON Schema

user:
  当前问题原文

assistant:
  <从这里开始生成>
```

真正送进模型的不是上面这段纯文本，而是 Qwen 固定 chat template 渲染后的 token IDs。system prompt 原文在 [`backend/harness/data/prompts/deepresearch.md`](../backend/harness/data/prompts/deepresearch.md)，工具契约在 [`backend/harness/data/tools/corpus.json`](../backend/harness/data/tools/corpus.json)，环境 preset 在 [`backend/harness/data/presets/deepresearch.json`](../backend/harness/data/presets/deepresearch.json)。

当前 prompt 的关键规则是：

- 只能访问冻结的英文维基语料，不能联网；
- 只能使用 search/open/answer 三个动作；
- search 只显示正文前 200 字，必要时必须 open；
- 不要把整个问题原样当 query，也不要重复同一 query；
- 不能先凭记忆猜出答案，再把答案放进 query；
- 最多 12 个 agent step；
- 答案必须是简短英文跨度，按 HotpotQA 规则精确匹配；
- citations 通常为两段，必须来自工具实际返回过的编号。

### 3.2 “工具契约”是什么

工具契约就是模型可调用函数的机器可读说明，包括名称、描述、参数类型、必填字段和是否结束本轮。

| 工具 | 输入 | 输出 | 是否结束 episode |
|---|---|---|---|
| `corpus_search` | `query: str`, `k: int=5` | top-k 编号、标题、前 200 字 | 否 |
| `corpus_open` | `doc_id: str` | 标题、meta、完整正文 | 否 |
| `corpus_answer` | `answer: str`, `citations: list[str]` | 固定确认消息 | 是 |

契约不只是给人看的文档。它会被嵌入 Qwen 工具调用模板，告诉模型应该生成怎样的 JSON；运行时 handler 还会再次检查参数类型和上限。

### 3.3 `corpus_search`、`corpus_open`、`corpus_answer` 的区别

`corpus_search` 在全局语料上运行 BM25，返回分数最高的段落，但不给模型看分数，只按排名返回候选、标题和短 snippet。

`corpus_open` 接受 search 返回的 `doc_id`，读取完整段落。search 与 open 分开，是为了让“先找实体，再读事实”成为真实的第二跳。

`corpus_answer` 只负责记录：

```text
答案已记录，本轮结束。
```

这句话表示“参数格式合法，答案已经写入事件日志”，**不表示答案正确**。episode 随即结束，verifier 在 episode 外读取事件日志，再与隐藏 gold answer 对比并计算 reward。若工具立即告诉模型对错，模型就可以反复试答案，把 verifier 当成答案 oracle。

### 3.4 “手写 BM25 索引”是什么意思

项目没有调用 Pyserini、Elasticsearch 或现成 BM25 包，而是用约一百行 Python 自己实现：

- 分词；
- 停用词过滤；
- 倒排表 `term -> [(doc ordinal, term frequency)]`；
- 文档长度与平均长度；
- IDF 和 BM25 score；
- top-k 排序和 JSON 持久化。

这不表示发明了新的检索公式。它使用经典 BM25，只是为了把 tokenizer、参数和排序行为固定在仓库中，避免依赖升级改变环境定义。

当前参数：

```text
k1 = 1.5
b  = 0.75
```

分词只保留长度至少为 2 的英文字母/数字 token，统一小写，去掉一小组英文停用词。索引内容是标题加正文，不把隐藏标注或任务答案放进去。

### 3.5 IDF 和 BM25 score 具体怎样算

对查询中的每个唯一 term：

```text
IDF(term) = ln(1 + (N - df + 0.5) / (df + 0.5))
```

其中：

- `N`：语料文档总数；
- `df`：包含该 term 的文档数；
- 外层 `1 +` 是平滑，保证 IDF 不会变成负数。

term 对某篇文档的贡献是：

```text
norm = 1 - b + b × |D| / avgdl

term_score = IDF(term) × tf × (k1 + 1)
                          ─────────────────
                          tf + k1 × norm
```

整篇文档的分数是所有查询 term 贡献之和。最后按分数从高到低排序；同分时按冻结语料顺序打破平局。

示意计算：假设 `N=66,581`、某词 `df=100`、它在一篇文档中出现 `tf=2`，该文档长度 150，平均长度 120：

```text
IDF  ≈ ln(1 + 66,481.5 / 100.5) ≈ 6.50
norm = 0.25 + 0.75 × 150/120    = 1.1875
TF 部分 = 2 × 2.5 / (2 + 1.5 × 1.1875) ≈ 1.322
该词贡献 ≈ 6.50 × 1.322 ≈ 8.59
```

如果 query 有多个词，就把它们的贡献相加。代码位置：[`backend/harness/corpus/index.py`](../backend/harness/corpus/index.py)。

---

## 4. 为什么先做教师采样和 SFT

一个没有见过工具协议的小模型，最开始很可能对同一道题采样 G 次都得 0 分。GRPO 的组内 advantage 是：

```text
A_i = (r_i - group_mean) / (group_std + ε)
```

如果全组 reward 都是 0，则均值是 0、标准差是 0，所有 advantage 都是 0，梯度也是 0。模型什么都学不到。

所以先让较强教师模型在**同一 system prompt、同一工具、同一 12 步限制、同一 verifier**下采样，再用通过 verifier 的轨迹做 rejection-sampling SFT。这叫 cold start。

### 4.1 教师模型采样多少

当前命令和默认值是：

```powershell
python -m rl.train.run_sft collect --split train -n 400 -G 4 `
  --model deepseek-chat --out rl/data/sft/teacher.jsonl
```

即抽 400 道题，每题采样 4 条轨迹，理论上共 1,600 条 rollout；默认并发 8。

要区分“当前默认采样方案”和“已发布 Qwen3-8B 权重的可核验历史事实”。交付清单确认历史 SFT 最终有 1,419 个 tokenized examples、训练 710 步，但原始启动 receipt 不完整，因此不能反过来断言公开权重一定严格使用了当前 `400 × 4` 参数。

### 4.2 verifier 是不是 reward

同一个 verifier 有两个用途：

- SFT 阶段：作为过滤器，只保留 reward 达标的成功示范；
- GRPO 阶段：输出每条 rollout 的标量 reward，随后变成 advantage。

因此“verifier”是判分逻辑，“reward”是它对某条轨迹算出的数值结果。

### 4.3 为什么按工具调用序列去重

去重在**同一道题内部**进行，不会拿不同题互相去重。

行为签名只取工具名称序列，不取参数。例如：

```text
轨迹 A：search → open → search → open → answer
轨迹 B：search → open → search → open → answer
```

即使 A、B 的 query 用词略有不同，它们教给模型的 Agent 结构仍然相同。两条都保留只会让某些容易题重复占据梯度，让模型记问题表面措辞，而不是增加新的行为示范。

### 4.4 为什么每题仍最多保留两条成功轨迹

去重后仍可能存在真正不同的成功路径，例如：

```text
路径 1：search → open → search → open → answer
路径 2：search → search → open → answer
```

保留多条能让模型看到同一道题并非只有一种合法策略，降低对单一轨迹的过拟合；限制为最多两条，则避免简单题因成功率高而淹没整个 SFT 数据集。

SFT 的默认筛选条件是：运行成功、答案正确、总 reward 至少 1.0、存在有效引用支撑、同题行为不重复、没有超过每题配额。

代码位置：[`rl/train/sft.py`](../rl/train/sft.py)。

---

## 5. Rollout 到底是什么

rollout 是：**固定当前策略参数，让模型从一道题开始，真实地与工具环境交互直到结束，并把整个过程记录为一条轨迹。**

一条 rollout 不等于模型的一次 forward。它可能包含多次“模型生成 → 工具执行 → 新观察返回 → 模型继续生成”。

### 5.1 一条训练 rollout 的内部链路

1. 从 active curriculum pool 选一道题。
2. 建立独立 session，把 system prompt、工具契约和问题组成 messages。
3. 使用仓库固定的 Qwen template 在训练进程中生成 `prompt_token_ids`。
4. 把 token IDs 发到 vLLM `/v1/completions`，而不是让服务端再次套 chat template。
5. vLLM 采样 assistant token，同时返回每个 token 的 ID 和 `logp_old`。
6. 本地解析 `<tool_call>...</tool_call>`。
7. 工具执行 search/open/answer，并把结果作为 tool message 追加进 session。
8. 若不是 answer，回到第 3 步；若 answer 或达到 12 步，episode 结束。
9. verifier 从完整事件日志抽取答案、引用、查询、打开过的段落等，计算 reward。
10. 保存完整 trajectory：事件、reward、token IDs、`logp_old`、环境哈希、耗时、adapter 名称。

### 5.2 一个具体示意例子

下面不是历史日志，而是一条符合当前机制的简化轨迹：

```text
user:
  The telenova "El Ardiente Secreto" was based on a novel
  published under what pen name?

assistant tool call 1:
  corpus_search({"query": "El Ardiente Secreto", "k": 5})

tool result:
  ...候选中出现 Jane Eyre / novela / adaptation 等线索...

assistant tool call 2:
  corpus_open({"doc_id": "491adda9ad93"})

tool result:
  ...完整段落把电视剧连接到小说 Jane Eyre...

assistant tool call 3:
  corpus_search({"query": "Jane Eyre pen name", "k": 5})

tool result:
  ...候选中出现 Charlotte Brontë 段落...

assistant tool call 4:
  corpus_open({"doc_id": "54453738366c"})

tool result:
  ...正文说明小说以 "Currer Bell" 名义出版...

assistant tool call 5:
  corpus_answer({
    "answer": "\"Currer Bell\"",
    "citations": ["491adda9ad93", "54453738366c"]
  })

tool result:
  答案已记录，本轮结束。

episode 外：
  verifier 对比隐藏 gold answer、检查引用和作弊规则，得到 reward。
```

### 5.3 rollout 并发数 16 是什么意思

GRPO 默认每步选 8 道题，每题采样 `G=8`，因此一次训练 step 要收集 64 条 trajectory。

`concurrency=16` 表示同一时刻最多有 16 个 episode 在等待模型或工具执行。某条先结束，下一条立即补位，直到 64 条全部完成。

它不表示：

- GPU 一次 forward 的 batch size 是 16；
- 每题生成 16 个答案；
- 一条轨迹内部并行执行 16 个步骤。

这里使用 continuous refill，而不是等固定的 16 条全部结束再开下一批，避免长轨迹拖住整批。

代码位置：[`rl/rollout/engine.py`](../rl/rollout/engine.py)。

---

## 6. 为什么必须固定模板并直接发送 token IDs

### 6.1 对象形式与字符串形式为什么会导致 token 偏移

事件日志中的工具参数通常保存为 JSON 字符串：

```json
{
  "name": "corpus_search",
  "arguments": "{\"query\": \"Talpa Holding\"}"
}
```

但 vLLM 服务端可能先把它解析为对象：

```json
{
  "name": "corpus_search",
  "arguments": {"query": "Talpa Holding"}
}
```

Qwen template 再执行 `tojson` 时：

- 对字符串执行 `tojson`，会额外生成引号和反斜杠；
- 对对象执行 `tojson`，会生成普通 JSON 对象。

人看起来是同一个工具调用，但 token 序列不同。如果 rollout 用对象形式，而 trainer 重建成字符串形式，那么从第一次工具调用开始，后面所有 token 位置都会整体错位；loss 计算的将不是模型真正采样过的 token。

### 6.2 当前代码怎样解决

训练侧不把字符串 prompt 交给 vLLM 的 chat endpoint：

1. 事件日志中的合法 `arguments` 字符串先 `json.loads` 为对象；
2. 本地用固定 Qwen template 渲染；
3. 本地 tokenizer 直接得到 `prompt_token_ids`；
4. token IDs 发给 `/v1/completions`，服务端不再做模板处理；
5. 返回 token IDs 后重新解码，必须与返回文本一致，否则立即拒绝这条轨迹。

所以你的理解是对的：这主要是为了避免推理引擎自身的模板、参数规范化和版本差异破坏训练对齐。项目还把 template SHA-256 写入轨迹，避免不同模板下的数据混在一起。

代码位置：[`rl/env/template.py`](../rl/env/template.py)、[`rl/env/policy_adapter.py`](../rl/env/policy_adapter.py)。

---

## 7. Reward 和 verifier 如何设计

### 7.1 outcome reward

HotpotQA 有标准答案，所以这里并不是“没有标准答案参考”。准确说法是：

- 模型和 prompt 看不到标准答案；
- verifier 可以读取任务里的标准答案；
- RL 不需要标准的目标 token 序列，只需要最终标量 reward。

答案按照 HotpotQA/SQuAD 规范做大小写、标点、冠词等归一化，然后检查 exact match。F1 会报告，但不进入训练 reward，避免模型通过多写词来对冲。

归一化具体包括：转小写、去 Unicode 标点、去掉 `a/an/the`、合并空格。yes/no 是一个有意保留的例外：只要归一化后第一个词是正确的 `yes` 或 `no`，后面附带简短解释也算正确。

### 7.2 grounding

模型提交的 citations 与两篇 `gold_doc_ids` 比较，计算 precision、recall 和 F1。引用正确证据的成功轨迹最多获得 `0.15 × grounding_f1` 的加分。

### 7.3 anti-gaming

以下任一情况会让整条轨迹 reward 直接归零：

- 引用了工具结果中从未出现过的 doc ID；
- 两跳题引用超过 6 篇，属于 citation spam；
- 在任何包含答案的证据返回之前，就把隐藏答案写进 search query。

最后一条对 yes/no、过短答案，以及答案本来就出现在题面中的 comparison 题有豁免，避免误杀。

### 7.4 shaping 是什么

shaping 是在“答对/答错”的稀疏结果奖励之外，加入描述过程质量的小奖励或惩罚，让正确轨迹之间也能分出好坏。

当前总 reward 可以写成：

```text
若作弊：R = 0

若答错：R = 0

若答对：
R = 1
    + 0.15 × grounding_f1
    - 0.05 × redundant_query_fraction
    - 0.05 × failed_answer_attempts
```

关键是 shaping 被 correctness gate 住：只有答对时才生效。否则训练初期大多数答案都错，模型可能发现“少搜索、立刻放弃”最省惩罚，最终学会不做任务。

代码位置：[`rl/verifiers/reward.py`](../rl/verifiers/reward.py)。

### 7.5 如何判断两次搜索“高度重复”

每个 query 被转成小写字母/数字 token 集合，然后与此前每个 query 计算 Jaccard 相似度：

```text
J(A, B) = |A ∩ B| / |A ∪ B|
```

阈值是 `0.85`。达到或超过阈值，就算 near duplicate。

假设 4 次搜索中，第 3、4 次分别与此前 query 高度重复，则：

```text
redundant_query_fraction = 2 / 4 = 0.5
efficiency penalty       = 0.05 × 0.5 = 0.025
```

这个惩罚也只在答案正确时扣除。代码位置：[`rl/verifiers/process.py`](../rl/verifiers/process.py)。

---

## 8. GRPO 怎样把 reward 变成参数更新

### 8.1 组内相对 advantage

对同一道题采样 G 条轨迹，得到 `r1 ... rG`。每条轨迹的 advantage 为：

```text
A_i = (r_i - mean(r_group)) / (std(r_group) + ε)
```

它回答的是：“这次尝试比我对同一道题的其他尝试更好还是更差？”因此不需要额外训练 value head。

全组 reward 相同，无论全 0 还是全高分，advantage 都为 0。这种 degenerate group 会直接跳过。

### 8.2 clipped policy loss

rollout 时记录旧策略对每个采样 token 的 `logp_old`。训练时当前策略重新计算 `logp`：

```text
ratio_t = exp(logp_t - logp_old_t)
```

策略损失使用 PPO 风格裁剪：

```text
L_policy = -min(ratio_t × A,
                clip(ratio_t, 1-0.2, 1+0.2) × A)
```

再加入相对于基座模型的 KL 项，默认系数 `0.02`。这里的参考模型不是另一份完整模型，而是暂时关闭 LoRA 的同一个基座。

### 8.3 “策略梯度通过 reward 回传”到底是什么意思

不是对 verifier、字符串 exact match 或 BM25 求导。reward 在反向传播时被当作常数。

真正可微的是当前策略对已采样 assistant token 给出的 `log πθ(token)`。reward 先变成 advantage，再作为权重告诉优化器：

- advantage 为正：提高这条轨迹中所选 token 的概率；
- advantage 为负：降低这些 token 的概率；
- advantage 为零：不更新。

因此 RL 可以没有“每个位置应该输出哪个标准 token”的标签。但本项目仍有隐藏标准答案，用它计算终局 reward；SFT 阶段则直接把成功教师轨迹当成 token 级监督目标。

### 8.4 为什么只 mask assistant token

一条完整轨迹含四类 token：

```text
system prompt | user question | assistant generation | tool result
```

真正由策略选择的只有 assistant generation，包括工具调用和最终回答。因此 loss mask 为：

```text
system = 0
user   = 0
tool   = 0
assistant = 1
```

也就是说，system/user/tool result 仍然作为上下文参加 forward，模型能注意到它们；但不要求模型去“预测”这些外部给定内容。每个 assistant turn 的 `<|im_end|>` 也在 mask 内，让模型学会停止。

### 8.5 为什么按所有有效 assistant token 总数归一化

当前轨迹总长约 1,800–3,300 token，但只有约 7–12% 是 assistant 可训练 token。

错误做法是先求每条序列的平均 loss，再对序列取平均。这样一条只有 20 个有效 token 的短轨迹与一条有 200 个有效 token 的长轨迹权重相同，长程 Agent 行为中的每个决策被系统性缩小。

当前做法类似 DAPO：

```text
loss = 所有有效 assistant token 的加权 loss 之和
       ─────────────────────────────────────
       batch 内有效 assistant token 的总数
```

这样每个实际决策 token 权重一致，长轨迹因为包含更多真实决策，自然贡献更多。代码位置：[`rl/train/grpo.py`](../rl/train/grpo.py)。

---

## 9. Active curriculum / active pool 是什么

GRPO 最需要“同一题有成功也有失败”的中等难度问题：

- 通过率约 0：全组失败，advantage 全 0；
- 通过率约 1：全组成功，advantage 也趋近 0；
- 中间通过率：不同 rollout 有差异，学习信号最强。

项目为每道题保留最近 16 次 rollout 的成功/失败结果。观察少于 8 次时先视为 active；之后只把估计通过率位于 `(0.05, 0.95)` 的题留在 active pool。

```text
pass rate ≤ 0.05：当前太难，暂时退休
0.05 < pass rate < 0.95：active，继续采样
pass rate ≥ 0.95：当前太容易，暂时退休
```

设计意图是让“退休”可逆，因为题目难度会随策略变化。但要注意当前实现的一个缺口：采样器通常只从 active 题中抽样，已退休题不会被周期性探测，也就没有新结果推动它重新进入 active pool；只有 active pool 整体为空时才会回退到全池。因此当前代码中的退休在大多数运行阶段实际上近似永久，若要真正可逆，需要加入少量 retired-question probe 或定期全池重标定。

它比静态难度过滤好，因为难度是相对于**正在训练的当前模型**定义的，而且会随训练不断变化。

代码位置：[`rl/train/curriculum.py`](../rl/train/curriculum.py)。

---

## 10. 一个 GRPO step 完整发生什么

当前默认参数下：

```text
questions_per_step = 8
group_size G       = 8
rollout 数         = 8 × 8 = 64
rollout concurrency= 16
训练 steps         = 500
```

一个 step 的顺序是：

1. 从 active pool 取 8 道题；
2. 每题用当前 LoRA 采样 8 条轨迹；
3. verifier 为 64 条轨迹打分；
4. reward 结果回灌 curriculum；
5. trajectory 被固定模板打包成 token IDs、assistant mask 和 `logp_old`；
6. 同题 reward 变成组内 advantage，退化组被丢弃；
7. 对有效 assistant token 计算 clipped GRPO loss + KL；
8. optimizer 更新 LoRA；
9. 保存 `policy-step-xxxxxx` adapter；
10. vLLM 卸载旧 adapter、热加载新 adapter；
11. 下一 step 用刚更新的策略采样，保持 on-policy；
12. 每 25 步在固定 dev 子集上做一次 temperature=0 的评估。

若第 10 步失败，训练 loss 仍可能变化，但 rollout 一直来自旧模型或基座，这是最危险的静默错误之一。因此启动前会检查 vLLM 是否开放运行时 LoRA 更新。

```mermaid
flowchart TD
    A["从 active curriculum<br/>选择 HotpotQA 问题"] --> B["system prompt<br/>+ 3 个工具 schema + 问题"]
    B --> C["本地 pinned template<br/>编码为 prompt token IDs"]
    C --> D["发送到 vLLM<br/>/v1/completions"]
    D --> E["采样 assistant token<br/>记录 token ID 与 logp_old"]
    E --> F{"模型动作"}
    F -->|corpus_search| G["BM25 搜索冻结语料"]
    F -->|corpus_open| H["读取完整段落"]
    G --> I["tool result 追加到事件日志"]
    H --> I
    I --> C
    F -->|corpus_answer / 无工具 / 达到 12 步| J["episode 结束"]
    J --> K["从事件日志抽取 Trace"]
    K --> L["Outcome + Grounding<br/>+ Anti-gaming verifier"]
    L --> M["标量 reward"]
    M --> N["同题 G 条轨迹<br/>计算组内 advantage"]
    N --> O["只训练 assistant token<br/>GRPO clipped loss + KL"]
    O --> P["更新并保存 LoRA"]
    P --> Q["热切换进 vLLM"]
    Q --> A
```

### 10.1 七个关键细节

1. **训练进程负责模板和分词。** 不把字符串 prompt 交给 vLLM 再套一遍可能变化的服务端模板；训练进程使用仓库内固定的 Qwen template 生成 `prompt_token_ids`，再调用 `/v1/completions`。
2. **`logp_old` 必须在 rollout 采样时记录，之后保持冻结。** vLLM 为每个实际采样 token 返回当时策略的对数概率；训练只能重新计算当前策略的 `logp`，不能用当前模型补算或覆盖 `logp_old`。
3. **工具执行结果先进入事件日志。** Assistant 生成工具调用后，Harness 执行 search/open/answer，并把调用和结果完整追加到 session event log。
4. **下一轮生成会看到完整历史。** 下一次模型调用的上下文包含 system prompt、用户问题、此前 assistant 工具调用以及对应的工具结果，因此多跳检索的信息能逐轮累积。
5. **完整 trajectory 结束后才打 reward。** Verifier 必须看到最终答案、全部引用、搜索词、打开过的段落和调用顺序，才能同时判断 outcome、grounding 与 anti-gaming。
6. **只训练策略真正生成的 token。** System、user、tool result 参与上下文计算，但 loss mask 为 0；assistant 的普通文本、工具调用和每轮结束符 `<|im_end|>` 的 mask 为 1。
7. **每次更新后立即热切换 LoRA。** 新 adapter 被保存并加载进 rollout 服务，下一 step 从刚更新的策略采样，维持 on-policy；否则 trainer 更新的是新模型，采样数据却持续来自旧模型。

### 10.2 为什么绝对不能在训练时重算 `logp_old`

`logp_old` 的含义不是“旧一点的某个概率”，而是：**生成这批 trajectory 时，行为策略对它实际选中每个 token 给出的概率。** 它是一次采样行为的历史记录，采样结束后必须像数据标签一样固定。

GRPO/PPO 的重要性比率为：

```text
ratio_t = exp(logp_current_t - logp_old_t)
```

两个量的职责不同：

- `logp_old_t`：rollout 时的采样策略，固定不变；
- `logp_current_t`：正在训练的当前策略，需要重新 forward，且参与梯度计算。

这个 ratio 用来测量“当前策略相对真正产生数据的策略移动了多少”。裁剪区间 `[0.8, 1.2]` 正是根据这个距离限制单次更新，防止当前策略突然远离 rollout 分布。

假设训练时用当前模型重新计算并覆盖 `logp_old`：

```text
错误做法：
logp_old := logp_current

于是：
ratio = exp(logp_current - logp_current) = 1
```

结果有三层问题：

1. **PPO/GRPO clipping 失效。** Ratio 永远位于裁剪区间中央，`clip_fraction` 会虚假地接近 0，看起来训练非常稳定，实际只是没有测量策略漂移。
2. **数据不再是相对于行为策略校正的。** 前一个 batch 更新参数后，后续 batch 的当前模型已经变了；用它重算“旧概率”等于改写采样历史，无法再判断数据究竟来自哪个策略。
3. **模板或 tokenizer 的细小差异会进一步破坏对齐。** 事后从文本重新分词可能得到不同 token 边界，即使数值能算出来，也未必对应 rollout 当时真正选中的 token。

训练开始时，如果 trainer 与 rollout 服务权重完全一致，`ratio` 本来就应当接近 1；区别在于，正确实现把 rollout 得到的 `logp_old` 固定下来。随着 optimizer 更新当前策略，`logp_current` 会变化，ratio 才能真实反映移动幅度并触发裁剪。项目因此要求 vLLM 在生成 token 的同一时刻返回 token IDs 和 log-probabilities，并检查二者严格对齐。

代码位置：[`rl/train/loop.py`](../rl/train/loop.py)、[`rl/train/run_grpo.py`](../rl/train/run_grpo.py)。

---

## 11. 推理侧：一个 prompt 输入后发生什么

推理/评测侧没有 advantage、optimizer 和反向传播。它只保留 Agent 环境循环：

```text
问题
 → system prompt + tools + user message
 → 当前 base + LoRA 生成下一次工具调用
 → 执行 corpus_search/open
 → 把工具结果加入上下文
 → 再生成
 → corpus_answer
 → 返回最终答案与引用
```

正式评测通常使用：

- `temperature=0`；
- `G=1`，每题只跑一次；
- 同一个固定模板和三个工具；
- 同样最多 12 步；
- 同一个 verifier 事后计算 pass@1、EM/F1、format、grounding、gave_up 等；
- 不需要保留 token logprobs，也不更新参数。

训练 rollout 与推理都执行相同的搜索 Agent，只是训练 rollout 还必须保存 token IDs 和 `logp_old`，并在结束后进入优化器。

把两种模式并排看会更清楚：

| | 训练 rollout | dev/test 评测 |
|---|---|---|
| temperature | `1.0` | `0.0` |
| top-p | `0.95` | `0.95` |
| 每题轨迹数 | `G=8`（默认） | `G=1` |
| 是否记录 `logp_old` | 是 | 否 |
| 是否反向传播 | 是 | 否 |
| 是否调用 verifier | 是 | 是，但只用于报告 |

普通网站中的 Harness 也采用“模型 → 工具 → 工具结果 → 再调用模型”的事件循环，但它的工具集合不是这里固定的三个 corpus 工具。只有使用 `deepresearch` preset、冻结语料和相同环境指纹时，才是本项目定义的 RL 任务。

---

## 12. 训练可视化与应该看哪些指标

独立仓库已加入一个不依赖第三方前端框架的本地 Dashboard：

```powershell
cd "D:\vs文件\rl"
python -m rl.dashboard.server
```

浏览器打开：`http://127.0.0.1:7860`

它每 5 秒读取 `rl/data/metrics/grpo.jsonl`，展示：

- mean reward；
- train pass@1 与固定 dev pass@1；
- loss、KL、entropy、clip fraction、grad norm；
- format valid、gave up、voided；
- active curriculum 题数；
- rollout 与 train 耗时；
- 最近 step 明细和当前 adapter。

指标不要孤立看：

| 指标 | 主要回答的问题 |
|---|---|
| `all_zero_groups` | 有多少组完全没有梯度？ |
| `clip_fraction` | 更新是否过小或已跑离采样策略？ |
| `kl` | LoRA 是否快速偏离基座？ |
| `entropy` | 探索是否正在坍塌？ |
| `format_valid` | 模型是否还遵守工具协议？ |
| `gave_up` | 模型是否学会提前放弃？ |
| `voided` | 模型是否在尝试利用 verifier？ |
| fixed dev pass@1 | reward 上升是否真的泛化？ |

---

## 13. 我们讨论到的改进方向

### 已经进入当前独立仓库

1. **Active curriculum / active pool**：动态跳过当前过难或过易、没有组内方差的题。
2. **固定 dev 周期评估**：不只看训练 reward，每 25 步记录固定题集 pass@1。
3. **训练可视化层**：直接观察 reward、准确率、格式、KL、熵、课程池和耗时。
4. **完整 step 快照**：先完成 adapter publish 和 dev eval，再把这一 step 写入 JSONL，避免可视化看到半条记录。

### 从现有结果看，下一轮最值得做

1. **修复格式合法率下降**：历史 test 从 SFT 的 162/459（35.3%）升到 GRPO-500 的 190/459（41.4%），但格式合法率下降。需要把“答案更准”和“协议更稳”同时优化。
2. **做 reward 消融**：对比 outcome-only、outcome+shaping，以及 grounding/efficiency 各自的贡献。
3. **补全 active pool 的恢复机制**：周期性抽取少量 retired 题重新估计通过率，再进一步按不确定性而不是均匀抽 active 题。
4. **保存完整训练 receipt**：历史公开权重缺少原始 launch/optimizer 配置，下一轮应把命令、commit、依赖、GPU、随机种子和所有超参一起归档。
5. **重点审计 reward hacking**：reward 上升时同步检查 `voided`、提前放弃、引用灌水和答案先于证据等行为。

---

## 14. 代码默认配置与历史正式实验要分开看

当前代码中的示例默认值是：

- 基座：`Qwen/Qwen2.5-1.5B-Instruct`；
- SFT：LoRA，默认 2 epochs、学习率 `1e-4`；
- GRPO：默认 500 steps、学习率 `1e-6`；
- `G=8`、clip epsilon `0.2`、KL coefficient `0.02`。

仓库保存的正式历史实验后来使用的是 **Qwen3-8B**：SFT 训练 710 steps、最终约 1,419 个 tokenized examples，随后进行 500 steps GRPO。

### Dev：457 题

| 模型 | 答对 | 正确率 | 格式合法 | 错误轨迹 | 放弃作答 |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B 基座 | 97/457 | 21.2% | — | — | — |
| SFT | 170/457 | 37.2% | 399/457 | 6 | 52 |
| GRPO-500 | 187/457 | 40.9% | 392/457 | 8 | 57 |

GRPO-500 相比 SFT 净增 `+3.7%`，配对 bootstrap 95% 区间为 `[+0.7%, +6.8%]`。

### Test：459 题

| 模型 | 答对 | 正确率 | 格式合法 | 错误轨迹 | 放弃作答 |
|---|---:|---:|---:|---:|---:|
| SFT | 162/459 | 35.3% | 405/459 | 2 | 52 |
| GRPO-500 | 190/459 | 41.4% | 393/459 | 6 | 60 |

GRPO-500 相比 SFT 净增 `+6.1%`，配对 bootstrap 95% 区间为 `[+3.1%, +9.2%]`。

这些结果支持“GRPO 提高了答案正确率”，但还不能推出 Agent 行为全面改善：GRPO 的格式合法数反而下降，而且历史实验只有一次主要训练，没有多随机种子复现。更重要的是，原始 launch receipt 和完整 optimizer 配置没有保存，因此当前代码默认参数不能被当作历史权重的精确训练参数。

可核验报告见 [`docs/experiments/README.md`](experiments/README.md)、[`dev-comparison.md`](experiments/dev-comparison.md) 和 [`test-comparison.md`](experiments/test-comparison.md)。

---

## 15. 公开权重

最终开放的是 LoRA adapter，不是可以单独运行的完整模型；加载时还需要 `Qwen/Qwen3-8B` 基座。

- [SFT LoRA](https://www.modelscope.cn/models/ljrname/PolyMe-Qwen3-8B-SFT)
- [GRPO-500 LoRA](https://www.modelscope.cn/models/ljrname/PolyMe-Qwen3-8B-GRPO-500)
- [GiGPO-500 LoRA](https://www.modelscope.cn/models/ljrname/PolyMe-Qwen3-8B-GiGPO-500)

公开数据集（ModelScope）：

- [PolyMe-HotpotQA-Teacher](https://www.modelscope.cn/datasets/ljrname/PolyMe-HotpotQA-Teacher)
- [PolyMe-HotpotQA-Splits](https://www.modelscope.cn/datasets/ljrname/PolyMe-HotpotQA-Splits)
- [PolyMe-HotpotQA-SFT-Clean](https://www.modelscope.cn/datasets/ljrname/PolyMe-HotpotQA-SFT-Clean)

如果目标是复现最终 RL 效果，应加载 GRPO-500；如果要研究 RL 带来的增量，则同时评估 SFT 和 GRPO-500。

---

## 16. 最容易混淆的十句话

1. 66,581 是去重后的全局段落数，不是题目数。
2. 模型运行时面对全库，不是只面对某题原配的 10 段。
3. BM25 公式是经典方法，项目只是自己固定实现，不是发明新算法。
4. `corpus_answer` 的“答案已记录”只表示提交成功，不表示答对。
5. verifier 在 SFT 中是过滤器，在 RL 中产生 reward。
6. 工具调用序列去重发生在同一道题内部。
7. rollout 是一整条多轮 Agent 轨迹，不是一次模型 forward。
8. reward 不可微；梯度通过被 advantage 加权的 token log-probability 更新策略。
9. tool result 会进入上下文，但 mask 为 0，不作为模型要学习预测的目标。
10. concurrency=16 是同时在途的 episode 数，不是 group size 或训练 batch size。

---

## 17. 代码导航

| 想复习什么 | 文件 |
|---|---|
| HotpotQA 读取、段落去重 | [`rl/corpus/hotpot.py`](../rl/corpus/hotpot.py) |
| 泄漏过滤与冻结切分 | [`rl/tasks/leakage.py`](../rl/tasks/leakage.py)、[`rl/tasks/split.py`](../rl/tasks/split.py) |
| 完整 system prompt | [`backend/harness/data/prompts/deepresearch.md`](../backend/harness/data/prompts/deepresearch.md) |
| 工具 JSON Schema | [`backend/harness/data/tools/corpus.json`](../backend/harness/data/tools/corpus.json) |
| BM25 实现 | [`backend/harness/corpus/index.py`](../backend/harness/corpus/index.py) |
| 三个工具 handler | [`backend/harness/tools/builtin/corpus.py`](../backend/harness/tools/builtin/corpus.py) |
| rollout 调度 | [`rl/rollout/engine.py`](../rl/rollout/engine.py) |
| prompt/token 对齐 | [`rl/env/template.py`](../rl/env/template.py)、[`rl/env/policy_adapter.py`](../rl/env/policy_adapter.py) |
| outcome/process/reward | [`rl/verifiers/`](../rl/verifiers/) |
| SFT 过滤与去重 | [`rl/train/sft.py`](../rl/train/sft.py) |
| GRPO 数学 | [`rl/train/grpo.py`](../rl/train/grpo.py) |
| active curriculum | [`rl/train/curriculum.py`](../rl/train/curriculum.py) |
| 完整训练循环 | [`rl/train/loop.py`](../rl/train/loop.py) |
| Dashboard | [`rl/dashboard/`](../rl/dashboard/) |

