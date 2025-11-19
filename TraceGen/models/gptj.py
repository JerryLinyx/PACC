# models/gptj.py
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from peft import LoraConfig, get_peft_model

def load_gptj_6b():
    model_id = "EleutherAI/gpt-j-6B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 1. Load Model (Training Mode)
    # Using FP16 to fit in memory
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    
    # 2. Apply LoRA
    # This drastically reduces trainable parameters and optimizer state memory
    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    )
    model = get_peft_model(model, peft_config)
    
    model.train()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    
    # Ensure all params are consistent dtype (FP16)
    model = model.half()

    # 3. Wrap in FSDP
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

    # 4. Input Generator
    def input_fn():
        batch_size = 1
        seq_len = 128
        
        input_ids = torch.randint(0, tok.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
        labels = input_ids.clone()
        
        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        return ((), batch)

    return fsdp_model, input_fn
