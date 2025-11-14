# models/gptj.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_gptj_6b():
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/gpt-j-6B",
        load_in_8bit=True,
        device_map="auto"
    ).eval()

    model.is_quantized_8bit = True

    prompt = "Summarize: " + ("Machine learning performance benchmarking " * 40)
    inputs = tok([prompt], return_tensors="pt", padding=True)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    def input_fn():
        kwargs = dict(max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        return ((), {**inputs, **kwargs})

    return model, input_fn
