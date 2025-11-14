# models/llama3p2.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_llama_3p2_3b():
    model_id = "unsloth/Llama-3.2-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    ).eval()

    # input device MUST follow local_rank
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    def input_fn(batch_size=1, seq_len=128):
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
            padding=True,
            truncation=True,
            max_length=seq_len
        ).to(device)

        return (), inputs

    return model, input_fn
