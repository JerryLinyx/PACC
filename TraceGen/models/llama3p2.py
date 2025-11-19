# models/llama3p2.py
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

def load_llama_3p2_3b():
    model_id = "unsloth/Llama-3.2-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # 1. Load Model (Training Mode)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.train()
    model.config.use_cache = False

    # 2. Wrap in FSDP
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        model = model.to(device)
        device_id = device
    else:
        device = torch.device("cpu")
        device_id = None

    fsdp_model = FSDP(
        model,
        device_id=device_id,
        use_orig_params=True,
    )

    # 3. Input Generator
    def input_fn():
        batch_size = 1
        seq_len = 256
        
        messages = [
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain the difference between CPU and GPU."}
            ]
        ] * batch_size

        prompts = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = tok(
            prompts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=seq_len
        )
        
        # Create labels for training
        inputs["labels"] = inputs["input_ids"].clone()
        
        # Move to device is handled by main loop if it's in batch dict?
        # r7525TrainTraceGen moves batch items to device.
        # But here we return ((), inputs).
        
        return (), inputs

    return fsdp_model, input_fn
