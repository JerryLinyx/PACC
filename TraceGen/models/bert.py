# models/bert.py
import os
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

def load_bert_large():
    model_id = "deepset/bert-large-uncased-whole-word-masking-squad2"
    tok = AutoTokenizer.from_pretrained(model_id)
    
    # 1. Load Model (Training Mode)
    model = AutoModelForQuestionAnswering.from_pretrained(model_id)
    model.train()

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
        # Create dummy batch
        batch_size = 8
        seq_len = 384
        
        input_ids = torch.randint(0, tok.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
        token_type_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
        
        # For QA, we need start_positions and end_positions for loss
        start_positions = torch.randint(0, seq_len, (batch_size,))
        end_positions = torch.randint(0, seq_len, (batch_size,))
        
        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "start_positions": start_positions,
            "end_positions": end_positions,
        }
        
        # model(**batch) -> outputs.loss exists
        return ((), batch)

    return fsdp_model, input_fn
