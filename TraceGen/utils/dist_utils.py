import os
import torch
import torch.distributed as dist



def setup_dist(backend="nccl"):
    """Initialize PyTorch distributed environment."""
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


def cleanup_dist():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def get_rank():
    return int(os.environ.get("RANK", "0"))


def get_world_size():
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank():
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_master():
    return get_rank() == 0


__all__ = [
    "setup_dist", "cleanup_dist",
    "get_rank", "get_world_size", "get_local_rank",
    "is_master"
]
