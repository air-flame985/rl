"""Single-node detached training and evaluation pipeline. No GPU use while queued."""
import contextlib
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess as sp
import time
import traceback
import urllib.request

ROOT = Path(os.environ["ROOT"])
STORE = Path(os.environ["STORE"])
RUN, LOG, CODE = ROOT/"run", ROOT/"logs", ROOT/"code"
BASE = STORE/"models/Qwen3-8B"
SFT = RUN/"sft"
RL = RUN/"gigpo"
EVAL = RUN/"test"
PY = str(ROOT/"env/bin/python")
STAGES = ["下载与安装", "环境自检", "SFT 训练", "三组基线", "GiGPO 训练", "GiGPO 评测", "完成"]
current = 0
message = ""
server = None


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def rows(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def progress():
    n = total = 0
    for repo in (BASE, STORE/"models/grpo", STORE/"models/sft", STORE/"data/teacher", STORE/"data/splits"):
        for f in read(repo/"revision.json").get("files", []):
            total += f["size"]
            try:
                n += max((p.stat().st_size for p in repo.glob(f["rfilename"]+"*")), default=0)
            except FileNotFoundError:
                pass
    return f"{n/1e9:.2f} / {total/1e9:.2f} GB"


def status(detail=None, state="running"):
    global message
    if detail is not None:
        message = detail
    sft = rows(RUN/"sft.jsonl")
    metrics = rows(RUN/"gigpo.jsonl")
    free = [shutil.disk_usage(p).free/2**30 for p in (ROOT, STORE)]
    data = dict(pipeline=True, state=state, phase=STAGES[current], detail=message,
                updated=datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                disk=f"剩余空间 · disk2 {free[0]:.1f} GiB · disk3 {free[1]:.1f} GiB",
                stages={name: ("done" if i < current or state == "complete" else
                               "pending" if i > current else "error" if state == "failed" else "current")
                        for i, name in enumerate(STAGES)},
                scores={key: read(EVAL/(key+".summary.json")) for key in ("base","sft","grpo","gigpo")},
                sft=sft[-1] if sft else None, rounds=len(metrics))
    data["scores"] = {k:v for k,v in data["scores"].items() if v}
    temp = RUN/"status.tmp"
    temp.write_text(json.dumps(data, ensure_ascii=False))
    temp.replace(RUN/"status.json")
    # STORE is read-only once downloads finish. All training writes go to ROOT.
    if state in ("running", "queued"):
        if free[0] < 3:
            raise RuntimeError("disk2 写入盘余量低于 3 GiB")
        if free[1] < 3 and not (RUN/"download.done").exists():
            raise RuntimeError("disk3 下载盘余量低于 3 GiB")


def stage(index, text):
    global current
    current = index
    print(datetime.datetime.now(), STAGES[index], text, flush=True)
    status(text)


def cmd_output(*args):
    return sp.check_output(args, text=True, timeout=20).strip()


def idle_gpus():
    # CUDA_DEVICE_ORDER=PCI_BUS_ID. Require nvidia-smi and CUDA to agree.
    devices = cmd_output("nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,memory.used,utilization.gpu",
                         "--format=csv,noheader,nounits")
    users = cmd_output("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits")
    busy = set()
    mine = set()
    for line in users.splitlines():
        uuid, pid = line.split(", ")
        busy.add(uuid)
        try:
            if Path("/proc", pid).stat().st_uid == os.getuid():
                mine.add(uuid)
        except FileNotFoundError:
            continue
    idle = []
    buses = []
    for line in devices.splitlines():
        idx, uuid, bus, used, util = line.split(", ")
        buses.append(bus)
        if uuid not in busy and used.isdigit() and int(used) < 300 and util == "0":
            idle.append(idx)
    if buses != sorted(buses):
        raise RuntimeError("GPU PCI order differs from device indices")
    return idle, len(mine)


def queue(count):
    stable = {}
    while True:
        try:
            idle, owned = idle_gpus()
        except (sp.SubprocessError, ValueError) as exc:
            status(f"读取 GPU 状态失败，稍后重试 · {exc}", "queued")
            stable = {}
            time.sleep(60)
            continue
        stable = {i:stable.get(i, 0)+1 for i in idle}
        eligible = [i for i in idle if stable[i] >= 3]
        if len(eligible) >= count and owned + count <= 4:
            return eligible[:count]
        status(f"等待 {count} 张空闲卡 · 当前空闲 {len(idle)} 张 · 本账号已使用 {owned} 张 · 每分钟复查", "queued")
        time.sleep(60)


def stop(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=75)
        except sp.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def spawn(name, cmd, cards=()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards),
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if name == "vllm":
        # The host nvcc 11.5 cannot compile FlashInfer's sampling kernels.
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    with (LOG/(name+".log")).open("a") as out:
        print(datetime.datetime.now(), cards, *cmd, file=out, flush=True)
        return sp.Popen(cmd, cwd=CODE, env=env, stdout=out, stderr=sp.STDOUT, start_new_session=True)


def run(name, cmd, cards=()):
    proc = spawn(name, cmd, cards)
    try:
        while proc.poll() is None:
            if server and server.poll() is not None:
                raise RuntimeError("vLLM 进程退出，请检查 logs/vllm.log")
            status()
            try:
                proc.wait(timeout=12)
            except sp.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError(f"{name} 退出码 {proc.returncode} · 详见 logs/{name}.log")
    finally:
        stop(proc)


class StartupMemoryConflict(RuntimeError):
    pass


def startup_memory_error(log, offset):
    # vLLM appends all launches to one file. Ignore previous failures.
    with log.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            if (b"Free memory on device" in line and
                    b"on startup is less than desired GPU memory utilization" in line):
                return line.decode(errors="replace").strip()
    return None


@contextlib.contextmanager
def serving(cards):
    global server
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = str(sk.getsockname()[1])
    url = "http://127.0.0.1:"+port
    log = LOG/"vllm.log"
    offset = log.stat().st_size if log.exists() else 0
    server = spawn("vllm", [PY, "-m", "rl.train.launch_vllm", "--base", BASE, "--gpus", ",".join(cards),
                            "--tp", "2", "--port", port, "--gpu-memory-utilization", "0.85",
                            "--max-model-len", "16384"], cards)
    try:
        status("正在加载 vLLM · GPU "+",".join(cards))
        deadline = time.monotonic()+1800
        while time.monotonic() < deadline and server.poll() is None:
            try:
                with urllib.request.urlopen(url+"/v1/models", timeout=5) as resp:
                    if str(BASE) in [m["id"] for m in json.load(resp)["data"]]:
                        break
            except (OSError, ValueError):
                pass
            status()
            time.sleep(10)
        else:
            if server.poll() is not None:
                error = startup_memory_error(log, offset)
                if error:
                    raise StartupMemoryConflict(error)
            raise RuntimeError("推理服务未能启动，详见 logs/vllm.log")
        yield url
    finally:
        stop(server)
        server = None


@contextlib.contextmanager
def gigpo_server(need_train):
    # vLLM startup can take minutes. The other two devices may be taken
    # during that interval. Release our server before rejoining the queue.
    conflicts = 0
    while True:
        cards = queue(4 if need_train else 2)
        infer = cards[-2:]
        training = cards[:-2]
        with contextlib.ExitStack() as stack:
            try:
                url = stack.enter_context(serving(infer))
            except StartupMemoryConflict as exc:
                conflicts += 1
                print(datetime.datetime.now(), infer, exc, flush=True)
                if conflicts > 5:
                    raise RuntimeError("推理卡连续显存不足，已重试 5 次，请检查 logs/vllm.log") from exc
                status(f"推理卡 {','.join(infer)} 启动时显存不足，重新排队 {conflicts}/5", "queued")
                time.sleep(60)
                continue
            if training:
                try:
                    idle, owned = idle_gpus()
                except (sp.SubprocessError, ValueError):
                    continue
                if not set(training).issubset(idle) or owned + len(training) > 4:
                    continue
            yield url, training, infer
            return


def evaluate(url, label, adapter):
    target = "基模 + 自训 SFT" if label == "sft" else label
    status(f"HotpotQA test · {target} · 459 题 · temperature 0")
    args = ["--adapter", adapter] if label == "sft" else ["--candidate", f"{label}={adapter}"]
    run("test-"+label, [PY, "-m", "rl.eval.run_policy", "--base", BASE, "--vllm", url,
                        "--split", "test", "--n", "0", "--out-dir", EVAL, "--concurrency", "16", *args])
    for key in (["base","sft"] if label == "sft" else [label]):
        summary = read(EVAL/(key+".summary.json"))
        if summary.get("completed") != 459 or summary["valid"] == 0:
            raise RuntimeError("评测无有效结果或题数不全 · "+key)
    unload(url, label+"-eval")


def unload(url, name):
    req = urllib.request.Request(url+"/v1/unload_lora_adapter",
                                 data=json.dumps({"lora_name": name}).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        resp.read()

def preflight():
    # Cross-check public teacher and splits against the frozen repository.
    import hashlib
    from collections import Counter
    teacher = next((STORE/"data/teacher").glob("*.jsonl"))
    with teacher.open("rb") as stream:
        digest = hashlib.sha256()
        counts = Counter()
        for line in stream:
            digest.update(line)
            counts[json.loads(line)["task_id"]] += 1
    if digest.hexdigest() != "614c4938cfef526ffec1bdb0ac7646c6e3acac0923013ca8f211cbd5aca6b021":
        raise ValueError("教师轨迹校验失败")
    for split in ("train", "dev", "test"):
        name = split+".jsonl"
        if (STORE/"data/splits"/name).read_bytes() != (CODE/"rl/data/splits"/name).read_bytes():
            raise ValueError("切分不匹配 "+split)
    ids = {json.loads(line)["task_id"] for line in (STORE/"data/splits/train.jsonl").read_text().splitlines()}
    if set(counts) != ids or set(counts.values()) != {4}:
        raise ValueError("教师数据覆盖异常")
    return teacher


def main():
    os.chdir(CODE)
    while True:
        deps = (RUN/"install.done").exists()
        data = (RUN/"data.done").exists()
        model = (RUN/"download.done").exists()
        if (RUN/"deps.failed").exists() and not deps:
            raise RuntimeError("训练依赖安装失败，检查 logs/deps.log")
        status(f"模型和数据 {progress()} · "+("训练环境已安装" if deps else "安装训练依赖中")+
               (" · 语料已核验" if data else " · 准备语料与索引"))
        if deps and model:
            break
        if not model and sp.run(["tmux","-S", str(ROOT/"tmp/sock"), "has-session","-t","=assets"],
                                stderr=sp.DEVNULL).returncode and not (RUN/"download.done").exists():
            raise RuntimeError("模型下载未完成，检查 logs/download.log")
        time.sleep(20)
    stage(1, "核验教师轨迹、冻结切分、分词器、损失和环境依赖")
    teacher = preflight()
    if not data:
        run("setup", [PY,"-m","rl.cli","setup","--model",BASE])
    run("checks", [PY, "-m", "rl.checks.rl_check","--offline"])
    run("tests", [PY, "-m", "unittest", "rl.checks.curriculum_check", "rl.checks.gigpo_check"])
    run("imports", [PY,"-c","import torch, vllm, peft, accelerate, transformers; print(torch.__version__, vllm.__version__, peft.__version__, accelerate.__version__, transformers.__version__)"])
    stage(2, "准备使用教师轨迹从 Qwen3-8B 训练 LoRA")
    train = [PY, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", "-m"]
    if not (RUN/"sft.done").exists():
        if rows(RUN/"sft.jsonl"):
            raise RuntimeError("SFT 有未完成的训练记录，需从检查点恢复，避免混写")
        cards = queue(2)
        status("DeepSeek 教师数据 · 7,632 条原始轨迹 · 2 epochs · GPU "+",".join(cards))
        run("sft", [*train, "rl.train.run_sft","train","--base",BASE,"--trajectories",teacher,
                    "--out",SFT,"--metrics",RUN/"sft.jsonl","--log-every","5","--checkpoint-every","200"], cards)
        if not (SFT/"adapter_model.safetensors").is_file():
            raise RuntimeError("SFT 未导出权重")
        (RUN/"sft.done").touch()
    stage(3, "基模、自训 SFT、公开 GRPO-500 对照")
    if not (RUN/"baselines.done").exists():
        with serving(queue(2)) as url:
            evaluate(url,"sft",SFT)
            evaluate(url,"grpo",STORE/"models/grpo")
        (RUN/"baselines.done").touch()
    stage(4, "GiGPO · 从自训 SFT 开始 · 500 轮")
    need_train = not (RUN/"gigpo.done").exists()
    resume = []
    if need_train and (RUN/"gigpo.jsonl").exists():
        from rl.train.training_snapshot import prepare_resume
        snapshot = prepare_resume(RL, RUN/"gigpo.jsonl")
        resume = ["--resume-snapshot", snapshot]
        status(f"恢复 GiGPO · 已保存 {len(rows(RUN/'gigpo.jsonl'))} 轮")
    with gigpo_server(need_train) as (url, training, infer):
        if need_train:
            status("GiGPO · 训练卡 "+",".join(training)+" · 采样卡 "+",".join(infer)+" · 8 题 × G=8 · KL 参考自训 SFT · 难题回放 10%")
            run("gigpo", [*train,"rl.train.run_grpo","--base",BASE,"--adapter",SFT,
                "--vllm",url,"--rollout-gpus",",".join(infer),"--vllm-tp","2",
                "--adv-estimator","gigpo","--gigpo-gamma","0.95","--gigpo-step-weight","1",
                "--steps","500","--questions-per-step","8","-G","8","--batch-size","64",
                "--reference-adapter",SFT,"--kl-coef","0.02",
                "--micro-batch-size","1","--concurrency","16","--top-p","1","--replay-ratio","0.1",
                "--metrics",RUN/"gigpo.jsonl","--adapter-root",RL,"--rolling-adapters",
                "--snapshot-every","10",*resume], training)
            if not (RL/"published.json").exists() or len(rows(RUN/"gigpo.jsonl")) != 500:
                raise RuntimeError("GiGPO 未完成 500 轮或未导出参数")
            (RUN/"gigpo.done").touch()
            unload(url, f"policy-step-{read(RL/'published.json')['step']:06d}")
        stage(5, "最后发布的 GiGPO 策略 · 完整测试集")
        evaluate(url,"gigpo",read(RL/"published.json")["path"])
    stage(6, "四组测试完成，已释放 GPU")
    status(state="complete")
    (RUN/"complete").touch()


if __name__ == "__main__":
    lock = (RUN/"pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        status(str(exc)[:400], "failed")
        raise SystemExit(1)
