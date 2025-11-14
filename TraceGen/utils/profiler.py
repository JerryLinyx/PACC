import os
import torch
from torch.profiler import (
    profile, ProfilerActivity, ExecutionTraceObserver,
    tensorboard_trace_handler, _ExperimentalConfig
)
from typing import Callable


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
    Unified PyTorch ET + Kineto synchronized profiling.

      - Host (ET): ExecutionTraceObserver -> <trace_dir>/<host_trace_filename>
      - Device (Kineto): Chrome Trace JSON -> <trace_dir>/<device_trace_filename>
    Also keep TensorBoard handler, for visualization if needed.

    """
    os.makedirs(trace_dir, exist_ok=True)

    host_path = os.path.join(trace_dir, host_trace_filename)
    device_path = os.path.join(trace_dir, device_trace_filename)

    # 1) register ET（Host）observer —— within same profile window of Kineto
    et = ExecutionTraceObserver().register_callback(host_path)
    et.start()

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    # 2) Kineto Configuration (CUDA sync timestamp)
    schedule = torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)

    # tb_handler = tensorboard_trace_handler(trace_dir)

    # 3) self on_trace_ready：simutaneously write TB & store a Kineto JSON
    def _on_ready(prof):
        prof.export_chrome_trace(device_path)

    # 4) real profiling run window
    with profile(
        activities=activities,
        schedule=schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
        on_trace_ready=_on_ready,
        execution_trace_observer=et,
        experimental_config=_ExperimentalConfig(enable_cuda_sync_events=True),
    ) as prof:
        for _ in range(iters):
            step_fn()
            prof.step()

    et.stop()
    et.unregister_callback()

    print(f"Saved ET → {host_path}")
    print(f"Saved Kineto → {device_path}")


__all__ = ["run_with_profiler"]
