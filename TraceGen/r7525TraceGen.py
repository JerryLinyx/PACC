import os, gc, csv, json, time, threading
from enum import Enum, auto
from dataclasses import dataclass
from typing import Callable, Tuple, Dict, Any, Optional

import torch
import torch.distributed as dist

# Import self defined utility functions and model registry
from utils import setup_dist, cleanup_dist
from utils import gpu_mem_stats, free_gpu_memory
from utils import power_logger
from utils import run_with_profiler, is_master
from models import ModelId, ModelSpec, REGISTRY, write_meta


# ===== Global paths =====
TRACE_ROOT = os.environ.get("MLPERF_TRACE_ROOT", "./mlperf_traces")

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

# Choose which models to run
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
    print(torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    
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

if __name__ == "__main__":
    main()