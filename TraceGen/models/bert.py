# models/bert.py
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

def load_bert_large():
    tok = AutoTokenizer.from_pretrained("deepset/bert-large-uncased-whole-word-masking-squad2")
    model = AutoModelForQuestionAnswering.from_pretrained(
        "deepset/bert-large-uncased-whole-word-masking-squad2"
    ).eval()

    if torch.cuda.is_available():
        model = model.cuda()

    device = next(model.parameters()).device

    def input_fn():
        inputs = tok(
            ["What is MLPerf?"], 
            ["MLPerf is a benchmark suite for ML systems."],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        return ((), inputs)

    return model, input_fn
