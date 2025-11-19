# models/deepseek_r1_distill_qwen_7b_fsdp_qlora.py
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
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

# DeepSeek R1 Distill Qwen 7B
MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

def _build_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok

def _build_model(tokenizer: AutoTokenizer):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    model.config.use_cache = False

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
    model = model.half()
    return model

def _make_io_fn(tokenizer: AutoTokenizer, max_length: int = 256, batch_size: int = 1, num_samples: int = 64):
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
        full_text = prompt + " " + out
        texts.append(full_text)

    enc = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    labels = input_ids.clone()
    num_total = input_ids.size(0)

    def make_io():
        idx = torch.randint(0, num_total, (batch_size,))
        batch = {
            "input_ids": input_ids[idx],
            "attention_mask": attention_mask[idx],
            "labels": labels[idx],
        }
        return (), batch

    return make_io

def load_deepseek_r1_distill_qwen_7b_fsdp_qlora():
    tokenizer = _build_tokenizer()
    model = _build_model(tokenizer)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        model = model.to(device)
        device_id = device
    else:
        device = torch.device("cpu")
        device_id = None

    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={Qwen2DecoderLayer},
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
        use_orig_params=True,
        sync_module_states=True if torch.cuda.is_available() else False,
    )

    make_io = _make_io_fn(tokenizer)
    return fsdp_model, make_io
