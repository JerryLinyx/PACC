# models/llama3_fsdp_qlora.py
"""
LLaMA 3.2 3B + LoRA + FSDP (use_orig_params=True) + Alpaca-Cleaned 数据集
用于：多卡训练 + NCCL 通信 + TraceGen 管道
"""

import os
import functools
import torch

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

LLAMA3_3B_ID = "meta-llama/Llama-3.2-3B-Instruct"


# -------------------------- Tokenizer --------------------------
def _build_tokenizer():
    tok = AutoTokenizer.from_pretrained(LLAMA3_3B_ID, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # LLaMA 一般没有 pad_token_id，这里统一一下
    tok.padding_side = "right"
    return tok


# -------------------------- Model (FP16 + LoRA) --------------------------
def _build_model(tokenizer: AutoTokenizer):
    """
    不用 4bit，直接 FP16 + LoRA，方便和 FSDP use_orig_params 配合，
    保证 dtype 和 requires_grad 不再出问题。
    """
    model = AutoModelForCausalLM.from_pretrained(
        LLAMA3_3B_ID,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=None,  # 由 FSDP 接管
    )

    model.config.use_cache = False  # 训练必须关 cache

    # ---- LoRA 适配器（只在注意力和 MLP 上套）----
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_cfg)

    # 统一成 FP16，避免混 dtype
    model = model.half()
    return model


# -------------------------- Alpaca 数据集 → batch 生成 --------------------------
def _make_io_fn(
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    batch_size: int = 4,
    num_samples: int = 64,
):
    """
    从 yahma/alpaca-cleaned 拉一小部分数据，预先 tokenize；
    每次 step_fn 调用时，从中随机采样一个 batch。
    """

    raw_ds = load_dataset("yahma/alpaca-cleaned", split=f"train[:{num_samples}]")

    texts = []
    for ex in raw_ds:
        instr = ex.get("instruction", "") or ""
        inp = ex.get("input", "") or ""
        out = ex.get("output", "") or ""

        if inp.strip():
            prompt = f"Instruction: {instr}\n\nInput: {inp}\n\nResponse:"
        else:
            prompt = f"Instruction: {instr}\n\nResponse:"

        # 简单模式：把完整 target 也拼进去，labels = input_ids
        full_text = prompt + " " + out
        texts.append(full_text)

    enc = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    input_ids = enc["input_ids"]          # [N, L]
    attention_mask = enc["attention_mask"]
    labels = input_ids.clone()

    num_total = input_ids.size(0)

    def make_io():
        # 随机采样一个 batch
        idx = torch.randint(0, num_total, (batch_size,))
        batch = {
            "input_ids": input_ids[idx],          # [B, L]
            "attention_mask": attention_mask[idx],
            "labels": labels[idx],
        }
        return (), batch

    return make_io


# -------------------------- Loader Entry --------------------------
def load_llama3_fsdp_qlora():
    """
    入口函数：返回 (fsdp_model, make_io_fn)

    - FSDP(use_orig_params=True)
    - auto_wrap_policy: 针对 LlamaDecoderLayer
    - mixed_precision: 全部 FP16
    """

    tokenizer = _build_tokenizer()
    model = _build_model(tokenizer)

    # ---- rank 对应的 GPU ----
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        model = model.to(device)
        device_id = device
    else:
        device = torch.device("cpu")
        device_id = None

    # ---- FSDP 配置 ----
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={LlamaDecoderLayer},
    )

    mp_policy = MixedPrecision(
        param_dtype=torch.float16,
        reduce_dtype=torch.float16,
        buffer_dtype=torch.float16,
    )

    fsdp_model = FSDP(
        model,
        device_id=device_id,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mp_policy,
        use_orig_params=True,   # 关键：避免 flatten 导致 requires_grad/dtype 冲突
        sync_module_states=True if torch.cuda.is_available() else False,
    )

    make_io = _make_io_fn(tokenizer)
    return fsdp_model, make_io