# %% [markdown]
# # CloudLab Real Trace Generator Benchmark | Power Aware Collective Communication 
# *Author: Yuxuan Lin (yl6061@columbia.edu)*
# 
# This notebook can be executed directly on **CloudLab node r7525(Clemson)** using 2 Tesla V100S GPU.  
# 
# To run the entire workflow:
# 1. Follow the [Document](./HowtoUseCloudLab.md), set up your reserved CloudLab node r7525(Clemson)
# 2. Open the notebook in Colab.  
# 2. Choose proper kernel and navigate to **Run all**.  
# 3. Wait for the profiling and power logging scripts to complete (6 mins expected).  
# 
# No additional configuration is required.

# %%
import os, gc, csv, json, time, threading
from enum import Enum, auto
from dataclasses import dataclass
from typing import Callable, Tuple, Dict, Any, Optional

import torch
import torch.distributed as dist
from torch.profiler import profile, ProfilerActivity, tensorboard_trace_handler
from torch.profiler import ExecutionTraceObserver, _ExperimentalConfig
from torch.profiler import record_function

import pynvml

# Evaluation and plotting
import glob, json
from pathlib import Path
import os, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print(torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# %%
# ===== Global paths =====
TRACE_ROOT = os.environ.get("MLPERF_TRACE_ROOT", "./mlperf_traces")

# ===== Distributed Setup =====
NUM_GPUS = int(os.environ.get("WORLD_SIZE", 1))
print("NUM_GPUS:", NUM_GPUS)

def setup_dist(backend="nccl"):
    """
    multi GPU initialization support torchrun.
    """
    if dist.is_initialized():
        return

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")
        print(f"[init] rank={rank}/{world} local_rank={local_rank}")
    else:
        print("[init] single GPU / no DDP")

# ===== Distributed Utils =====
def get_rank():
    return int(os.environ.get("RANK", "0"))

def get_world_size():
    return int(os.environ.get("WORLD_SIZE", "1"))

def get_local_rank():
    return int(os.environ.get("LOCAL_RANK", "0"))

def is_master():
    return get_rank() == 0

def cleanup_dist():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()



# ===== GPU memory helpers =====
def gpu_mem_stats(prefix=""):
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"{prefix} GPU mem: allocated={alloc:.2f} GB, reserved={reserved:.2f} GB / total={total:.1f} GB")

def free_gpu_memory():
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gc.collect()

# ===== Power Logger (NVML) =====
def power_logger(log_path: str, interval: float = 0.1, stop_flag: list = None, t0: Optional[float]=None):
    """Sample GPU power/util with NVML into CSV. Safe no-op if NVML unavailable."""
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception as e:
        print(f"[PowerLogger] NVML not available: {e}. Skip power logging.")
        # write minimal header to avoid downstream errors
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f); writer.writerow(["timestamp_s","power_W","gpu_util","mem_util"])
        return

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_s","power_W","gpu_util","mem_util"])
        while stop_flag and not stop_flag[0]:
            ts = time.time() - (t0 if t0 else 0.0)
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # W
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            writer.writerow([f"{ts:.6f}", f"{power:.3f}", util.gpu, util.memory])
            time.sleep(interval)
    try:
        pynvml.nvmlShutdown()
    except:
        pass

def run_with_profiler(step_fn: Callable[[], None],
                      iters: int,
                      trace_dir: str,
                      wait: int = 0,
                      warmup: int = 0,
                      active: int = 1,
                      repeat: int = 1,
                      host_trace_filename: str = "pytorch_et.json",
                      device_trace_filename: str = "kineto_trace.json"):
    """
    同步采集：
      - Host (ET): ExecutionTraceObserver -> <trace_dir>/<host_trace_filename>
      - Device (Kineto): Chrome Trace JSON -> <trace_dir>/<device_trace_filename>
    同时保留 TensorBoard handler，便于可视化。
    """

    os.makedirs(trace_dir, exist_ok=True)
    host_path = os.path.join(trace_dir, host_trace_filename)
    device_path = os.path.join(trace_dir, device_trace_filename)

    # 1) 注册 ET（Host）观察器 —— 与 Kineto 在同一 profile 窗口内
    et = ExecutionTraceObserver().register_callback(host_path)
    et.start()

    # 2) Kineto 配置（含 CUDA 同步时间戳，保证与 ET 对齐更稳）
    schedule = torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)
    tb_handler = tensorboard_trace_handler(trace_dir)
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    # 3) 自定义 on_trace_ready：同时写 TB & 明确落盘一个 Kineto JSON
    def _on_trace_ready(prof):
        # try:
        #     tb_handler(prof)                      # 原有 TB 输出（包含 *.pt.trace.json 等）
        # except Exception:
        #     pass
        prof.export_chrome_trace(device_path)     # 明确导出一个 Kineto JSON，供 chakra_trace_link 使用


    # 4) 真正的同步采集窗口
    with profile(
        activities=activities,
        schedule=schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
        on_trace_ready=_on_trace_ready,
        execution_trace_observer=et,                                # ⭐ 关键：把 ET 绑进同一个窗口
        experimental_config=_ExperimentalConfig(enable_cuda_sync_events=True),  # ⭐ 关键：对齐 GPU 时间
    ) as prof:
        for _ in range(iters):
            step_fn()
            prof.step()  # 推进 schedule，触发 on_trace_ready

    # 5) 结束 ET
    et.stop()
    et.unregister_callback()

    print(f"✅ ET host trace:   {host_path}")
    print(f"✅ Kineto device trace: {device_path}")
    print(f"✅ TB trace written under: {trace_dir}")

# %%
# ===== Model Enum =====
class ModelId(Enum):
    RESNET50 = auto()
    RETINANET = auto()
    BERT_LARGE_QA = auto()
    RNNT = auto()
    GPTJ_6B = auto()
    LLAMA_3P2_3B = auto()

@dataclass
class ModelSpec:
    name: str
    loader: Callable[[], Tuple[torch.nn.Module, Callable[[], Tuple[Tuple, Dict[str, Any]]]]]
    steps: int = 20  # number of forward steps for profiling
    notes: str = ""

# Utility: write meta.json per model
def write_meta(trace_dir: str, spec: ModelSpec, extra: Dict[str, Any]):
    meta = {
        "model": spec.name,
        "steps": spec.steps,
        "notes": spec.notes,
        **extra,
    }
    with open(os.path.join(trace_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

# %%
import torch
import torch.nn as nn
import torchvision
from torchvision import models
from transformers import AutoModelForCausalLM, AutoTokenizer

# ===== 1) ResNet50 (ImageNet) =====
def load_resnet50():
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).eval()
    if torch.cuda.is_available(): model = model.cuda()

    def input_fn():
        x = torch.randn(8, 3, 224, 224, device="cuda" if torch.cuda.is_available() else "cpu")
        return ( (x,), {} )
    return model, input_fn

# ===== 2) RetinaNet (OpenImages-ish) =====
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
def load_retinanet():
    model = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT).eval()
    if torch.cuda.is_available(): model = model.cuda()

    def input_fn():
        # List[Tensor], here 2 images of 640x640
        images = [torch.randn(3, 640, 640, device="cuda" if torch.cuda.is_available() else "cpu") for _ in range(2)]
        return ( (images,), {} )
    return model, input_fn

# ===== 3) BERT-Large (SQuAD-like QA) =====
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
def load_bert_large():
    tok = AutoTokenizer.from_pretrained("deepset/bert-large-uncased-whole-word-masking-squad2")
    model = AutoModelForQuestionAnswering.from_pretrained("deepset/bert-large-uncased-whole-word-masking-squad2").eval()
    if torch.cuda.is_available(): model = model.cuda()

    def input_fn():
        inputs = tok(["What is MLPerf?"], ["MLPerf is a benchmark suite for ML systems."],
                     return_tensors="pt", padding=True, truncation=True, max_length=384)
        if torch.cuda.is_available(): inputs = {k:v.cuda() for k,v in inputs.items()}
        return ( (), inputs )
    return model, input_fn

# ===== 4) RNN-T (LibriSpeech) =====
import torchaudio
def load_rnnt():
    # bundle = torchaudio.pipelines.RNNT_BASE_LIBRISPEECH
    # model = bundle.get_model().eval()
    # if torch.cuda.is_available(): model = model.cuda()
    # sample_rate = bundle.sample_rate  # 16000

    # # 3s of audio, batch=1
    # waveform = torch.randn(1, sample_rate * 3, device="cuda" if torch.cuda.is_available() else "cpu")
    # lengths = torch.tensor([waveform.size(1)], device=waveform.device, dtype=torch.int32)

    # def input_fn():
    #     return ( (waveform, lengths), {} )
    # return model, input_fn

    """
    Construct a simplified RNN-T–like model to mimic LibriSpeech pipeline structure.
    Contains CNN frontend + BiLSTM encoder + FC projection + softmax.
    """

    class MiniRNNT(nn.Module):
        def __init__(self, input_dim=80, hidden_dim=256, num_classes=29):
            super().__init__()
            # Conv subsampling (mimic encoder frontend)
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
            )
            # BiLSTM encoder
            self.encoder = nn.LSTM(
                hidden_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True
            )
            # Projection + softmax
            self.fc = nn.Linear(hidden_dim * 2, num_classes)
            self.softmax = nn.LogSoftmax(dim=-1)

        def forward(self, x):
            # x: (B, T, F)
            x = x.transpose(1, 2)  # (B, F, T)
            x = self.conv(x)
            x = x.transpose(1, 2)  # (B, T', C)
            out, _ = self.encoder(x)
            out = self.fc(out)
            return self.softmax(out)

    model = MiniRNNT().eval()
    if torch.cuda.is_available():
        model = model.cuda()

    # Dummy input: 3 s @ 16 kHz → 48000 samples → 300 frames (80-dim log-mel)
    dummy = torch.randn(1, 300, 80, device="cuda" if torch.cuda.is_available() else "cpu")

    def input_fn():
        return ((dummy,), {})

    return model, input_fn

# # ===== 5) 3D-UNet (Medical) =====
# from monai.networks.nets import UNet
# def load_unet3d():
#     # Moderate channels to fit widely: (16,32,64,128,256)
#     model = UNet(spatial_dims=3, in_channels=1, out_channels=3,
#                  channels=(16,32,64,128,256), strides=(2,2,2,2)).eval()
#     if torch.cuda.is_available(): model = model.cuda()

#     # 128^3 volume (batch=1)
#     vol = torch.randn(1, 1, 128, 128, 128, device="cuda" if torch.cuda.is_available() else "cpu")

#     def input_fn():
#         return ( (vol,), {} )
#     return model, input_fn

# ===== 5) GPT-J 6B (Summarization-like) =====
def load_gptj_6b():
    # Use 8-bit to reduce memory pressure; requires bitsandbytes
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/gpt-j-6B",
        load_in_8bit=True,
        device_map="auto"
    ).eval()

    model.is_quantized_8bit = True

    prompt = "Summarize: " + ("Machine learning performance benchmarking " * 40)
    inputs = tok([prompt], return_tensors="pt", padding=True)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    def input_fn():
        # Use short generation to keep steps fast and stable
        kwargs = dict(max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        return ( (), {**inputs, **kwargs} )
    return model, input_fn
# ===== 6) Llama 3.2 3B (Unsloth Instruct) =====
def load_llama_3p2_3b():
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_id = "unsloth/Llama-3.2-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    ).eval()

    # ✅ Notebook-style conversational prompt
    def make_inputs(batch_size=1, seq_len=128, device="cuda"):
        # Chat-style prompts — can easily scale for multiple samples
        messages = [
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain the difference between CPU and GPU."}
            ]
        ] * batch_size

        # Apply chat template (this is key to match unsloth format)
        prompts = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Tokenize → standard causal LM inputs
        inputs = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=seq_len
        ).to(device)

        # ✅ 返回 args/kwargs 格式与 trace pipeline 兼容
        return (), inputs  # args为空tuple，inputs是kwargs dict

    return model, make_inputs


# %%
REGISTRY: Dict[ModelId, ModelSpec] = {
    ModelId.RESNET50: ModelSpec(
        name="Resnet50",
        loader=load_resnet50,
        steps=20,
        notes="Image classification, 224x224, batch=8"
    ),
    ModelId.RETINANET: ModelSpec(
        name="RetinaNet",
        loader=load_retinanet,
        steps=20,
        notes="Object detection, 640x640, list of images len=2"
    ),
    ModelId.BERT_LARGE_QA: ModelSpec(
        name="BERT_Large_QA",
        loader=load_bert_large,
        steps=20,
        notes="QA (SQuAD-like), seq_len<=384, batch=1"
    ),
    ModelId.RNNT: ModelSpec(
        name="RNN-T",
        loader=load_rnnt,
        steps=20,
        notes="ASR Emformer RNNT, 3s audio, batch=1"
    ),
    # ModelId.UNET3D: ModelSpec(
    #     name="unet3d",
    #     loader=load_unet3d,
    #     steps=20,
    #     notes="Medical 3D-UNet, 128^3 volume"
    # ),
    ModelId.GPTJ_6B: ModelSpec(
        name="GPTJ-6b",
        loader=load_gptj_6b,
        steps=20,
        notes="Causal LM (8-bit), short generation"
    ),
    ModelId.LLAMA_3P2_3B: ModelSpec(
      name="LLaMA-3.2-3B",
      loader=load_llama_3p2_3b,
      steps=20,   # 和 GPTJ-6B 保持一致；需要更快可改小
      notes="Causal LM (FP16), short generation"
  ),
}

# %%
def generate_trace_for_model(spec: ModelSpec, root: str = TRACE_ROOT):
    """
    Run inference for one model under torchrun (multi-GPU) or single GPU
    with profiler and NVML power logging. Each rank writes its own trace and power CSV.
    Ensures long enough runtime: at least 15 iterations for stable traces and power CSV.
    """

    # ------------ 1) 分布式初始化（如果还没 init） ------------
    setup_dist()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # ------------ 2) 每个 rank 建立自己的输出路径 ------------
    assert callable(spec.loader), f"Invalid loader for {spec.name}"

    trace_dir = os.path.join(root, spec.name, f"rank{rank}")
    os.makedirs(trace_dir, exist_ok=True)
    power_csv = os.path.join(trace_dir, f"power_{spec.name}_rank{rank}.csv")

    # ------------ 3) Load model & IO ------------
    model, make_io = spec.loader()
    # Skip .to('cuda') for 8-bit quantized models (e.g., GPT-J)
    if torch.cuda.is_available() and not (
        getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_quantized_8bit", False)
    ):
        device = torch.device(f"cuda:{local_rank}")
        model = model.to(device)
    model.eval()

    # ------------ 4) NVML Power Logger ------------
    stop_flag = [False]
    t0 = time.time()
    th = threading.Thread(target=power_logger, args=(power_csv, 0.1, stop_flag, t0))
    th.start()
    if rank == 0:
        print(f"⚡ Power logging started → {power_csv}")
    # ------------ 5) Define inference step_fn ------------
    # ---- One iteration function (single forward) ----
    def step_fn():
        args, kwargs = make_io()
        with torch.no_grad():
            if torch.cuda.is_available():
                with torch.amp.autocast('cuda'):
                    _ = model(*args, **kwargs)
                torch.cuda.synchronize(local_rank)
            else:
                _ = model(*args, **kwargs)

    # ------------ 6) Profiler 参数（只改输出文件名） ------------
    # ---- Profile N iterations (≥ 15) ----
    iters = max(getattr(spec, "steps", 20), 20)
    gpu_mem_stats(prefix=f"[{spec.name}] before (rank={rank})")

    # ====== 同步采集：强烈建议 active=1、iters>=1 ======
    run_with_profiler(
        step_fn=step_fn,
        iters=max(1, min(3, spec.steps)),          # 留 1~3 步就够抓窗口；其余迭代不影响 ET+Kineto 合并
        trace_dir=trace_dir,
        wait=0, warmup=0, active=1, repeat=1,      # 关键：同步窗口（与 ET 对齐）
        host_trace_filename=f"host_{rank}.json",
        device_trace_filename=f"device_{rank}.json",
    )

    gpu_mem_stats(prefix=f"[{spec.name}] after (rank={rank})")

    # ------------ 7) Stop Power Logger ------------
    # ---- Stop NVML ----
    stop_flag[0] = True
    th.join()
    if rank == 0:
        print(f"⚡ Power logging stopped → {power_csv}")

    # ------------ 8) Meta ----------------
    write_meta(trace_dir, spec, extra={
        "trace_dir": trace_dir,
        "power_log": power_csv,
        "device": torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu",
        "dtype": "amp" if torch.cuda.is_available() else "fp32",
        "iters": iters,
        "rank": rank,
        "world_size": world,
    })

    # ------------ 9) Cleanup ------------
    del model
    free_gpu_memory()
    print(f"🧹 Rank {rank}: Freed GPU after {spec.name}")

    # ensure all rank finish
    if world > 1:
        dist.barrier()

# %%
# Choose which models to run (exclude LLM family if you prefer)
models_to_run = [
    # ModelId.RESNET50,
    # ModelId.RETINANET,
    # ModelId.BERT_LARGE_QA,
    # ModelId.RNNT,
    # ModelId.GPTJ_6B,  # If A100 40GB present; on T4/L4 may still work but tighter
    ModelId.LLAMA_3P2_3B
]

# ======= Multi-GPU / Single-GPU Launcher =======

def main():
    setup_dist()   # safe for 1 GPU / N GPU

    trace_root = TRACE_ROOT
    if is_master():
        print("Trace root:", trace_root)
    os.makedirs(trace_root, exist_ok=True)

    for mid in models_to_run:
        spec = REGISTRY[mid]
        if is_master():
            print(f"\n===== Running {spec.name} ({spec.notes}) =====")
        generate_trace_for_model(spec, root=trace_root)

    cleanup_dist()

    if is_master():
        print("\n All selected models completed. Traces and power logs are under:", trace_root)


main()


# if __name__ == "__main__":
#     main()

# %% [markdown]
# ## Evaluation

# %%
def list_traces(root=TRACE_ROOT):
    print(f"== Listing traces under {root} ==")
    for sub in sorted(Path(root).glob("*")):
        if not sub.is_dir(): continue
        print(f"\n[{sub.name}]")
        # power log
        for p in sub.glob("power_*.csv"):
            print(" -", p.name, f"({p.stat().st_size} bytes)")
        # trace json(s)
        for j in sub.rglob("*.json"):
            print(" -", j.relative_to(sub))

list_traces()

# %%
import os, glob, json
import pandas as pd
import matplotlib.pyplot as plt

models = sorted([m for m in os.listdir(TRACE_ROOT) if os.path.isdir(os.path.join(TRACE_ROOT, m))])

def is_compute_name(name: str) -> bool:
    n = name.lower()
    # aten:: / gemm / matmul as compute events
    return ("aten::" in n) or ("gemm" in n) or ("matmul" in n)

def short_label(s: str, maxlen: int = 36) -> str:
    return s if len(s) <= maxlen else (s[:18] + "…" + s[-17:])

def load_device_trace_events(model_dir):
    """
    优先读取同步收集的 device trace (e.g., device_0.json)。
    只保留 ph='X' 且带 dur 的完整事件。
    """
    # 1) 先找 device_*.json 或 kineto_trace.json
    candidate_files = glob.glob(os.path.join(TRACE_ROOT, model_dir, "**", "device_*.json"), recursive=True)
    if not candidate_files:
        candidate_files = glob.glob(os.path.join(TRACE_ROOT, model_dir, "**", "kineto_trace.json"), recursive=True)
    # 兼容旧 trace
    if not candidate_files:
        candidate_files = glob.glob(os.path.join(TRACE_ROOT, model_dir, "**", "trace*.json"), recursive=True)

    if not candidate_files:
        print(f"⚠️ No device trace JSON found for {model_dir}")
        return []

    trace_path = sorted(candidate_files)[-1]
    try:
        with open(trace_path) as f:
            trace = json.load(f)
        if "traceEvents" not in trace:
            print(f"⚠️ No traceEvents in {trace_path}")
            return []
        events = [e for e in trace["traceEvents"] if e.get("ph") == "X" and "dur" in e]
        return events
    except Exception as e:
        print(f"⚠️ Failed to load {model_dir} trace {trace_path}: {e}")
        return []

def top_ops_for_model(model_dir, topn=5):
    """
    读取 device trace，按算子聚合总时长并取 Top-N。
    """
    events = load_device_trace_events(model_dir)
    if not events:
        return pd.DataFrame()

    compute = [e for e in events if is_compute_name(e.get("name", ""))]
    if not compute:
        return pd.DataFrame()

    df = pd.DataFrame([{"name": e["name"], "dur": e.get("dur", 0)} for e in compute])
    df = df.groupby("name", as_index=False)["dur"].sum()
    df["dur_ms"] = df["dur"] / 1000.0  # µs → ms
    df = df.sort_values("dur_ms", ascending=False).head(topn)
    df["label"] = df["name"].apply(short_label)
    df["model"] = model_dir
    return df[["model", "name", "label", "dur_ms"]]

# === 汇总所有模型的 Top-N ===
dfs = []
for m in models:
    df = top_ops_for_model(m, topn=5)
    if not df.empty:
        dfs.append(df)

if not dfs:
    raise RuntimeError("❌ No valid device trace files found.")
df_all = pd.concat(dfs, ignore_index=True)

# === 绘图 ===
import math
models_present = sorted(df_all["model"].unique())
n = len(models_present)
ncols = 3
nrows = math.ceil(n / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4*nrows), squeeze=False)

for idx, m in enumerate(models_present):
    ax = axes[idx // ncols, idx % ncols]
    sub = df_all[df_all["model"] == m].sort_values("dur_ms", ascending=True)
    ax.barh(sub["label"], sub["dur_ms"], color="steelblue")
    ax.set_title(m)
    ax.set_xlabel("Total duration (ms)")
    ax.tick_params(axis="y", labelsize=8)
    ax.invert_yaxis()

# 关闭未使用的 subplot
for j in range(n, nrows * ncols):
    axes[j // ncols, j % ncols].axis("off")

plt.tight_layout()
plt.show()

# %%
sns.set_theme(style="whitegrid", font_scale=1.2)

def load_power_csvs(trace_root=TRACE_ROOT):
    records = []
    for model in sorted(os.listdir(trace_root)):
        model_dir = os.path.join(trace_root, model)
        if not os.path.isdir(model_dir):
            continue

        # ✅ 新逻辑：递归查找 rank*/power_*.csv
        pattern = os.path.join(model_dir, "rank*", f"power_{model}_rank*.csv")
        files = glob.glob(pattern)

        if not files:
            print(f"⚠️ No power files found for {model}")
            continue

        for fpath in files:
            try:
                df = pd.read_csv(fpath)
                if df.empty:
                    continue

                # ✅ 统一列名，保持你原来的 timestamp_s, power_W 语义
                if "time" in df.columns:
                    df.rename(columns={"time": "timestamp_s"}, inplace=True)
                if "power_w" in df.columns:
                    df.rename(columns={"power_w": "power_W"}, inplace=True)

                df["model"] = model
                df["rank"] = os.path.basename(os.path.dirname(fpath))  # rank0, rank1...
                records.append(df)

            except Exception as e:
                print(f"Failed to read {fpath}: {e}")

    if not records:
        raise RuntimeError("No valid multi-rank power CSV files found under trace_root")

    return pd.concat(records, ignore_index=True)

# ---- Load ----
dfp = load_power_csvs()
print("✅ Loaded power data for:", dfp["model"].unique())

# ---- Compute summary ----
avg_power = dfp.groupby("model")["power_W"].mean().reset_index().sort_values("power_W", ascending=False)
peak_power = dfp.groupby("model")["power_W"].max().reset_index()
print("\nAverage power (W):\n", avg_power)
print("\nPeak power (W):\n", peak_power)

# ---- 1️⃣ Power trace comparison ----
plt.figure(figsize=(10,6))
for model, sub in dfp.groupby("model"):
    sub_sorted = sub.sort_values("timestamp_s")
    # Smooth with moving average if long enough
    if len(sub_sorted) > 5:
        sub_sorted["power_W"] = sub_sorted["power_W"].rolling(window=5, min_periods=1).mean()
    plt.plot(sub_sorted["timestamp_s"], sub_sorted["power_W"], label=model)
plt.xlim(0, 2.5)
plt.xlabel("Time (s)")
plt.ylabel("Power (W)")
plt.title("GPU Power Trace Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ---- 2️⃣ Average Power bar chart ----
plt.figure(figsize=(9,5))
sns.barplot(data=avg_power, x="model", y="power_W", palette="viridis")
for i, v in enumerate(avg_power["power_W"]):
    plt.text(i, v + 1, f"{v:.1f}W", ha="center", fontsize=11)
plt.title("Average GPU Power per Model")
plt.ylabel("Average Power (W)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ---- 3️⃣ GPU Utilization boxplot ----
if "gpu_util" in dfp.columns:
    plt.figure(figsize=(9,5))
    sns.boxplot(data=dfp, x="model", y="gpu_util", palette="Set2")
    plt.title("GPU Utilization Distribution per Model")
    plt.ylabel("GPU Utilization (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


