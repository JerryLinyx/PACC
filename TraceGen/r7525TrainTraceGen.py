# r7525TrainTraceGen.py
"""
在 R7525 (2x V100-32GB) 上：
- 使用 LLaMA 3.2 3B + LoRA + FSDP(use_orig_params=True)
- 真实训练若干 step
- 通过 ExecutionTraceObserver + torch.profiler 收集 host/device trace
- 同时用 NVML power_logger 记录功耗
"""

import os
import time
import threading
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Tuple, Dict, Any, Optional

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

# 自己的工具函数
from utils import (
    setup_dist,
    cleanup_dist,
    gpu_mem_stats,
    free_gpu_memory,
    power_logger,
    run_with_profiler,
    is_master,
)
from models import ModelId, ModelSpec, REGISTRY, write_meta

# ===== Global paths =====
TRACE_ROOT = os.environ.get("MLPERF_TRACE_ROOT", "./mlperf_traces")


# ======= 单个模型的 Trace 生成（训练版） =======
def generate_trace_for_model(spec: ModelSpec, root: str = TRACE_ROOT):
    """
    针对一个模型运行若干 training step:
      - 使用 FSDP/LoRA 训练 (forward + backward + optimizer.step)
      - 通过 torch.profiler + ExecutionTraceObserver 记录 ET + Kineto trace
      - 用 NVML power_logger 记录功耗
    """

    # dist 已在 main 里初始化，这里只读环境变量
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    # ------------ 1) 输出路径 ------------
    assert callable(spec.loader), f"Invalid loader for {spec.name}"

    trace_dir = os.path.join(root, spec.name, f"rank{rank}")
    os.makedirs(trace_dir, exist_ok=True)
    power_csv = os.path.join(trace_dir, f"power_{spec.name}_rank{rank}.csv")

    # ------------ 2) 加载模型 & 输入构造函数 ------------
    # loader 内部已经：
    #  - 加载 LLaMA3-3B
    #  - 注入 LoRA
    #  - 用 FSDP(use_orig_params=True) 包裹
    #  - 根据 LOCAL_RANK 放到对应 GPU
    model, make_io = spec.loader()
    assert isinstance(model, FSDP), "Expected FSDP-wrapped model from spec.loader()"

    # ------------ 3) Optimizer（只训练 requires_grad=True 参数）------------
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError(
            f"[{spec.name}] No trainable parameters found; "
            "check that LoRA adapters are correctly marked requires_grad=True."
        )

    optimizer = torch.optim.AdamW(trainable_params, lr=2e-4)

    # ------------ 4) NVML Power Logger ------------
    stop_flag = [False]
    t0 = time.time()
    th = threading.Thread(target=power_logger, args=(power_csv, 0.1, stop_flag, t0))
    th.start()
    if rank == 0:
        print(f"⚡ Power logging started → {power_csv}")

    # ------------ 5) Training Step （包含 backward + NCCL）------------
    def step_fn():
        model.train()

        # ---- 1. 从 Alpaca 构造 batch ----
        args, batch = make_io()  # args 目前为空 tuple

        # ---- 2. 移动到当前 device ----
        if torch.cuda.is_available():
            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.to(device, non_blocking=True)

        # ---- 3. 梯度清零 ----
        optimizer.zero_grad(set_to_none=True)

        # ---- 4. 前向传播 ----
        if torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(*args, **batch)
        else:
            outputs = model(*args, **batch)

        # ---- 5. Loss 计算 ----
        # ---- 5. Loss 计算 ----
        loss = None
        if isinstance(outputs, dict):
            # Case A: RetinaNet (returns dict of scalar losses in train mode)
            # or other models returning dict
            if "loss" in outputs:
                loss = outputs["loss"]
            else:
                # Sum all values if they are scalars (RetinaNet style)
                loss = sum(outputs.values())
        elif hasattr(outputs, "loss") and outputs.loss is not None:
            # Case B: HuggingFace models with loss computed
            loss = outputs.loss
        
        if loss is None:
            # Case C: Output is logits (ResNet, or HF without labels)
            # We need to compute loss manually using batch['labels']
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            
            if "labels" in batch:
                labels = batch["labels"].to(logits.device)
                if logits.dim() == 2: # ResNet: [B, NumClasses]
                    loss = torch.nn.functional.cross_entropy(logits, labels)
                elif logits.dim() == 3: # RNNT / LM: [B, Seq, Vocab]
                    # Flatten for CrossEntropy
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    loss = torch.nn.functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100
                    )
            else:
                 raise RuntimeError("Could not compute loss: outputs has no loss, and batch has no labels.")

        # ---- 6. backward + step（这里会触发 NCCL 通信）----
        loss.backward()
        optimizer.step()

        # ---- 7. GPU 同步保证 profiler 对齐 ----
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)

    # ------------ 6) Profiler 参数 ------------
    iters = max(getattr(spec, "steps", 5), 1)
    gpu_mem_stats(prefix=f"[{spec.name}] before (rank={rank})")

    # 运行 1~3 步就足够生成稳定的 trace
    prof_iters = max(1, min(3, iters))

    run_with_profiler(
        step_fn=step_fn,
        iters=prof_iters,
        trace_dir=trace_dir,
        wait=0,
        warmup=0,
        active=1,
        repeat=1,
        host_trace_filename=f"host_{rank}.json",
        device_trace_filename=f"device_{rank}.json",
    )

    gpu_mem_stats(prefix=f"[{spec.name}] after (rank={rank})")

    # ------------ 7) 停止 NVML logger ------------
    stop_flag[0] = True
    th.join()
    if rank == 0:
        print(f"⚡ Power logging stopped → {power_csv}")

    # ------------ 8) 写 meta 信息 ------------
    write_meta(
        trace_dir,
        spec,
        extra={
            "trace_dir": trace_dir,
            "power_log": power_csv,
            "device": torch.cuda.get_device_name(local_rank)
            if torch.cuda.is_available()
            else "cpu",
            "dtype": "fp16+FSDP(use_orig_params)+LoRA",
            "iters": iters,
            "rank": rank,
            "world_size": world,
        },
    )

    # ------------ 9) 清理显存 ------------
    del model
    free_gpu_memory()
    print(f"🧹 Rank {rank}: Freed GPU after {spec.name}")

    # ------------ 10) rank 间同步 ------------
    if world > 1 and dist.is_initialized():
        dist.barrier()


# ========== 要运行的模型 ==========
models_to_run = [
    # ModelId.LLAMA3_FSDP_QLORA,
    # ModelId.LLAMA3_1_8B_FSDP_QLORA,
    # ModelId.MISTRAL_7B_FSDP_QLORA,
    # ModelId.GEMMA2_9B_FSDP_QLORA,
    # ModelId.QWEN2_5_7B_FSDP_QLORA,
    # ModelId.DEEPSEEK_R1_DISTILL_QWEN_7B_FSDP_QLORA,
    # ModelId.RESNET50,
    # ModelId.BERT_LARGE_QA,
    # ModelId.GPTJ_6B,
    # ModelId.RETINANET,
    # ModelId.RNNT,
]


# ======= Multi-GPU / Single-GPU Launcher =======
def main():
    print(torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # 初始化 distributed（env://）
    setup_dist()  # safe for both single/multi GPU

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
        print(
            "\n All selected models completed. "
            "Traces and power logs are under:",
            trace_root,
        )


if __name__ == "__main__":
    main()