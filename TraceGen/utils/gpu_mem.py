import torch, gc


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


__all__ = ["gpu_mem_stats", "free_gpu_memory"]
