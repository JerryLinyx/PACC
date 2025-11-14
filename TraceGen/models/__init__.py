from .registry import ModelId, ModelSpec, write_meta, REGISTRY

# loaders
from .resnet import load_resnet50
from .retinanet import load_retinanet
from .bert import load_bert_large
from .rnnt import load_rnnt
from .gptj import load_gptj_6b
from .llama3p2 import load_llama_3p2_3b
from .llama3_fsdp_qlora import load_llama3_fsdp_qlora

# register
REGISTRY.update({
    ModelId.RESNET50: ModelSpec("ResNet50", load_resnet50, 20, "Image classification, batch=8"),
    ModelId.RETINANET: ModelSpec("RetinaNet", load_retinanet, 20, "Object detection 640x640"),
    ModelId.BERT_LARGE_QA: ModelSpec("BERT-Large-QA", load_bert_large, 20, "SQuAD QA"),
    ModelId.RNNT: ModelSpec("RNN-T", load_rnnt, 20, "ASR RNNT"),
    ModelId.GPTJ_6B: ModelSpec("GPTJ-6B", load_gptj_6b, 20, "Causal LM (8-bit)"),
    ModelId.LLAMA_3P2_3B: ModelSpec("LLaMA-3.2-3B", load_llama_3p2_3b, 20, "Causal LM FP16"),
    ModelId.LLAMA3_FSDP_QLORA: ModelSpec("LLaMA3-3B-FSDP-QLoRA", load_llama3_fsdp_qlora, 5, "3B QLoRA 4bit + FSDP FULL_SHARD"),
})

__all__ = [
    "ModelId", "ModelSpec", "REGISTRY", "write_meta",
    "load_resnet50", "load_retinanet", "load_bert_large",
    "load_rnnt", "load_gptj_6b", "load_llama_3p2_3b", "load_llama3_fsdp_qlora",
]
