import os, csv, time
from typing import Optional
import pynvml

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

__all__ = ["power_logger"]