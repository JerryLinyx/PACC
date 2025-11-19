from .registry import ModelId, ModelSpec, write_meta, REGISTRY

# loaders
from .resnet import load_resnet50
from .retinanet import load_retinanet
from .bert import load_bert_large
from .rnnt import load_rnnt
from .gptj import load_gptj_6b
from .llama3p2 import load_llama_3p2_3b
from .llama3_fsdp_qlora import load_llama3_fsdp_qlora
from .llama3_1_8b_fsdp_qlora import load_llama3_1_8b_fsdp_qlora
from .mistral_7b_fsdp_qlora import load_mistral_7b_fsdp_qlora
from .gemma2_9b_fsdp_qlora import load_gemma2_9b_fsdp_qlora
from .qwen2_5_7b_fsdp_qlora import load_qwen2_5_7b_fsdp_qlora
from .deepseek_r1_distill_qwen_7b_fsdp_qlora import load_deepseek_r1_distill_qwen_7b_fsdp_qlora

# register
REGISTRY.update({
    ModelId.RESNET50: ModelSpec("ResNet50", load_resnet50, 20, "Image classification, batch=8"),
    ModelId.RETINANET: ModelSpec("RetinaNet", load_retinanet, 20, "Object detection 640x640"),
    ModelId.BERT_LARGE_QA: ModelSpec("BERT-Large-QA", load_bert_large, 20, "SQuAD QA"),
    ModelId.RNNT: ModelSpec("RNN-T", load_rnnt, 20, "ASR RNNT"),
    ModelId.GPTJ_6B: ModelSpec("GPTJ-6B", load_gptj_6b, 20, "Causal LM (8-bit)"),
    ModelId.LLAMA_3P2_3B: ModelSpec("LLaMA-3.2-3B", load_llama_3p2_3b, 20, "Causal LM FP16"),
    ModelId.LLAMA3_FSDP_QLORA: ModelSpec("LLaMA3-3B-FSDP-QLoRA", load_llama3_fsdp_qlora, 5, "3B QLoRA 4bit + FSDP FULL_SHARD"),
    ModelId.LLAMA3_1_8B_FSDP_QLORA: ModelSpec("LLaMA-3.1-8B-FSDP-QLoRA", load_llama3_1_8b_fsdp_qlora, 5, "8B QLoRA FP16 + FSDP"),
    ModelId.MISTRAL_7B_FSDP_QLORA: ModelSpec("Mistral-7B-v0.3-FSDP-QLoRA", load_mistral_7b_fsdp_qlora, 5, "7B QLoRA FP16 + FSDP"),
    ModelId.GEMMA2_9B_FSDP_QLORA: ModelSpec("Gemma-2-9B-FSDP-QLoRA", load_gemma2_9b_fsdp_qlora, 5, "9B QLoRA FP16 + FSDP"),
    ModelId.QWEN2_5_7B_FSDP_QLORA: ModelSpec("Qwen2.5-7B-FSDP-QLoRA", load_qwen2_5_7b_fsdp_qlora, 5, "7B QLoRA FP16 + FSDP"),
    ModelId.DEEPSEEK_R1_DISTILL_QWEN_7B_FSDP_QLORA: ModelSpec("DeepSeek-R1-Distill-Qwen-7B-FSDP-QLoRA", load_deepseek_r1_distill_qwen_7b_fsdp_qlora, 5, "7B QLoRA FP16 + FSDP"),
})

__all__ = [
    "ModelId", "ModelSpec", "REGISTRY", "write_meta",
    "load_resnet50", "load_retinanet", "load_bert_large",
    "load_rnnt", "load_gptj_6b", "load_llama_3p2_3b", "load_llama3_fsdp_qlora",
    "load_llama3_1_8b_fsdp_qlora", "load_mistral_7b_fsdp_qlora", "load_gemma2_9b_fsdp_qlora",
    "load_qwen2_5_7b_fsdp_qlora", "load_deepseek_r1_distill_qwen_7b_fsdp_qlora",
]
