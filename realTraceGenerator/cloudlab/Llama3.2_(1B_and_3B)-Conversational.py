# Generated from Llama3.2_(1B_and_3B)-Conversational.ipynb
# Equivalent Python script

# %% Cell 5
# %%capture
import os
import re
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise ImportError("PyTorch must be installed before running this script.") from exc

# Uncomment and adapt the following helper if you want the script to auto-install runtime dependencies.
# import subprocess, sys
# def install_dependencies():
#     if "COLAB_" not in "".join(os.environ.keys()):
#         subprocess.run([sys.executable, "-m", "pip", "install", "unsloth"], check=True)
#     else:
#         v = re.match(r"[0-9\\.]{3,}", str(torch.__version__)).group(0)
#         xformers = f\"xformers=={'0.0.32.post2' if v == '2.8.0' else '0.0.29.post3'}\"
#         subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
#                         "bitsandbytes", "accelerate", xformers, "peft", "trl", "triton",
#                         "cut_cross_entropy", "unsloth_zoo"], check=True)
#         subprocess.run([sys.executable, "-m", "pip", "install",
#                         "sentencepiece", "protobuf", "datasets>=3.4.1,<4.0.0",
#                         "huggingface_hub>=0.34.0", "hf_transfer"], check=True)
#         subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "unsloth"], check=True)
#     subprocess.run([sys.executable, "-m", "pip", "install", "transformers==4.55.4"], check=True)
#     subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "trl==0.22.2"], check=True)

# %% Cell 6
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

# %% Cell 7
print("Running in server mode; Google Drive mounting is disabled.")

# %% Cell 8
TRACE_DIR = Path(os.getenv("TRACE_DIR", "llama32_profile/trace"))
TRACE_DIR.mkdir(parents=True, exist_ok=True)

# %% Cell 10
from unsloth import FastLanguageModel
import torch
max_seq_length = 2048 # Choose any! We auto support RoPE Scaling internally!
dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = True # Use 4bit quantization to reduce memory usage. Can be False.

# 4bit pre quantized models we support for 4x faster downloading + no OOMs.
fourbit_models = [
    "unsloth/Meta-Llama-3.1-8B-bnb-4bit",      # Llama-3.1 2x faster
    "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "unsloth/Meta-Llama-3.1-70B-bnb-4bit",
    "unsloth/Meta-Llama-3.1-405B-bnb-4bit",    # 4bit for 405b!
    "unsloth/Mistral-Small-Instruct-2409",     # Mistral 22b 2x faster!
    "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
    "unsloth/Phi-3.5-mini-instruct",           # Phi-3.5 2x faster!
    "unsloth/Phi-3-medium-4k-instruct",
    "unsloth/gemma-2-9b-bnb-4bit",
    "unsloth/gemma-2-27b-bnb-4bit",            # Gemma 2x faster!

    "unsloth/Llama-3.2-1B-bnb-4bit",           # NEW! Llama 3.2 models
    "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    "unsloth/Llama-3.2-3B-bnb-4bit",
    "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",

    "unsloth/Llama-3.3-70B-Instruct-bnb-4bit" # NEW! Llama 3.3 70B!
] # More models at https://huggingface.co/unsloth

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-3B-Instruct", # or choose "unsloth/Llama-3.2-1B-Instruct"
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
    # token = "hf_...", # use one if using gated models like meta-llama/Llama-2-7b-hf
)

# %% Cell 12
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
)

# %% Cell 13
from torch.profiler import profile, record_function, ProfilerActivity
from transformers import TrainerCallback

class MemoryCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            alloc = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"[step {int(state.global_step)}] GPU mem: allocated={alloc:.2f} GB, reserved={reserved:.2f} GB")

def run_with_profiler(
    run_fn,
    tb_dir: Path | str = TRACE_DIR,
    wait: int = 0,
    warmup: int = 0,
    active: int = 3,
):
    tb_dir = Path(tb_dir)
    tb_dir.mkdir(parents=True, exist_ok=True)
    sched = torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=sched,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(tb_dir)),
        # record_shapes=True,
        profile_memory=True,
        # with_stack=True,
    ) as prof:
        with record_function("Llama3.2_Training"):
            result = run_fn()
    print(f"✅ Trace 已保存到 TensorBoard 目录：{tb_dir}")
    return result

# %% Cell 15
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3.1",
)

def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(convo, tokenize = False, add_generation_prompt = False) for convo in convos]
    return { "text" : texts, }

from datasets import load_dataset
dataset = load_dataset("mlabonne/FineTome-100k", split = "train")

# %% Cell 17
from unsloth.chat_templates import standardize_sharegpt
dataset = standardize_sharegpt(dataset)
dataset = dataset.map(formatting_prompts_func, batched = True,)

# %% Cell 19
dataset[5]["conversations"]

# %% Cell 21
dataset[5]["text"]

# %% Cell 23
from trl import SFTConfig, SFTTrainer
from transformers import DataCollatorForSeq2Seq
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    data_collator = DataCollatorForSeq2Seq(tokenizer = tokenizer),
    packing = False, # Can make training 5x faster for short sequences.
    args = SFTConfig(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        # num_train_epochs = 1, # Set this for 1 full training run.
        max_steps = 3,
        learning_rate = 2e-4,
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none", # Use this for WandB etc
    ),
)

# %% Cell 25
from unsloth.chat_templates import train_on_responses_only
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|start_header_id|>user<|end_header_id|>\n\n",
    response_part = "<|start_header_id|>assistant<|end_header_id|>\n\n",
)

# %% Cell 27
tokenizer.decode(trainer.train_dataset[5]["input_ids"])

# %% Cell 28
space = tokenizer(" ", add_special_tokens = False).input_ids[0]
tokenizer.decode([space if x == -100 else x for x in trainer.train_dataset[5]["labels"]])

# %% Cell 30
# @title Show current memory stats
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")

# %% Cell 31
# trainer_stats = trainer.train()

# 加入显存监控
trainer.add_callback(MemoryCallback())

# 用 profiler 包裹训练
trainer_stats = run_with_profiler(lambda: trainer.train())

# %% Cell 33
# @title Show final memory and time stats
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
used_percentage = round(used_memory / max_memory * 100, 3)
lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
print(
    f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training."
)
print(f"Peak reserved memory = {used_memory} GB.")
print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
print(f"Peak reserved memory % of max memory = {used_percentage} %.")
print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")

# %% Cell 34
# %cd gdrive/My Drive/llama32_profile/trace
# %pwd
# %ls

# %% Cell 35
import json

with open("8383137bab86_5300.1760149810398664995.pt.trace.json", "r") as f:
    trace = json.load(f)

# trace 是一个字典
print(trace.keys())  # ['traceEvents', 'displayTimeUnit', ...]

# 所有的事件都在 trace['traceEvents'] 列表里
events = trace['traceEvents']

# 示例：过滤出 CUDA kernel
cuda_events = [e for e in events if "stream" in e.get("name", "").lower()]
print(f"Total CUDA events: {len(cuda_events)}")

# 看一个事件的结构
print(cuda_events[0])

# %% Cell 36
import json
from collections import Counter

# ========== 配置 ==========
input_trace_path = "8383137bab86_5300.1760149810398664995.pt.trace.json"
BYTES_PER_ELEM = 4  # FP32

# ========== 读取 Trace ==========
with open(input_trace_path, "r") as f:
    trace = json.load(f)

events = trace["traceEvents"]
print(f"✅ Loaded trace with {len(events)} total events")

# ========== 过滤 Compute / Communication ==========
astra_events = []
for e in events:
    name = e.get("name", "").lower()
    if e.get("ph") != "X":
        continue

    if "nccl" in name:
        op_type = "all_reduce"
    elif "aten::" in name or "gemm" in name or "matmul" in name:
        op_type = "compute"
    else:
        continue

    astra_events.append((op_type, e))

print(f"✅ Filtered {len(astra_events)} useful events (compute+comm)")

# ========== 打印总体信息 ==========
compute_count = sum(1 for op, _ in astra_events if op == "compute")
comm_count = sum(1 for op, _ in astra_events if op == "all_reduce")

print(f"🧮 Compute ops: {compute_count}")
print(f"📡 AllReduce ops: {comm_count}")

# ========== Top Operator 统计 ==========
op_name_counter = Counter(e["name"] for _, e in astra_events)
print("🏆 Top 10 ops by frequency:")
for name, count in op_name_counter.most_common(10):
    print(f"  {name}: {count} times")

# ========== 通信 size 估算统计 ==========
sizes = []
for op_type, e in astra_events:
    if op_type == "all_reduce":
        shape = e.get("args", {}).get("Input dims")
        if shape:
            numel = 1
            for s in shape[0]:
                numel *= s
            sizes.append(numel * BYTES_PER_ELEM)

if sizes:
    print(f"📊 AllReduce size stats (bytes): min={min(sizes)}, max={max(sizes)}, mean={sum(sizes)/len(sizes):.2f}")
else:
    print("⚠️ No communication sizes found (shape info may be missing)")

# ========== 预览事件 ==========
print("\n🪄 Preview of first 5 useful events:")
for i, (op_type, e) in enumerate(astra_events[:5]):
    print(f"\nEvent {i+1}")
    print(f"  op_type: {op_type}")
    print(f"  name: {e.get('name')}")
    print(f"  ts: {e.get('ts')}")
    print(f"  dur: {e.get('dur')}")
    print(f"  args: {e.get('args')}")

# %% Cell 37
# %load_ext tensorboard
# %tensorboard --logdir "{TRACE_DIR}"

# %% Cell 38
trace_export_path = TRACE_DIR / "llama32_trace.json"
print(f"Trace artifacts available locally at: {trace_export_path}")

# %% Cell 40
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3.1",
)
FastLanguageModel.for_inference(model) # Enable native 2x faster inference

messages = [
    {"role": "user", "content": "Continue the fibonnaci sequence: 1, 1, 2, 3, 5, 8,"},
]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize = True,
    add_generation_prompt = True, # Must add for generation
    return_tensors = "pt",
).to("cuda")

outputs = model.generate(input_ids = inputs, max_new_tokens = 64, use_cache = True,
                         temperature = 1.5, min_p = 0.1)
tokenizer.batch_decode(outputs)

# %% Cell 42
FastLanguageModel.for_inference(model) # Enable native 2x faster inference

messages = [
    {"role": "user", "content": "Continue the fibonnaci sequence: 1, 1, 2, 3, 5, 8,"},
]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize = True,
    add_generation_prompt = True, # Must add for generation
    return_tensors = "pt",
).to("cuda")

from transformers import TextStreamer
text_streamer = TextStreamer(tokenizer, skip_prompt = True)
_ = model.generate(input_ids = inputs, streamer = text_streamer, max_new_tokens = 128,
                   use_cache = True, temperature = 1.5, min_p = 0.1)

# %% Cell 44
model.save_pretrained("lora_model")  # Local saving
tokenizer.save_pretrained("lora_model")
# model.push_to_hub("your_name/lora_model", token = "...") # Online saving
# tokenizer.push_to_hub("your_name/lora_model", token = "...") # Online saving

# %% Cell 46
if False:
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "lora_model", # YOUR MODEL YOU USED FOR TRAINING
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    FastLanguageModel.for_inference(model) # Enable native 2x faster inference

messages = [
    {"role": "user", "content": "Describe a tall tower in the capital of France."},
]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize = True,
    add_generation_prompt = True, # Must add for generation
    return_tensors = "pt",
).to("cuda")

from transformers import TextStreamer
text_streamer = TextStreamer(tokenizer, skip_prompt = True)
_ = model.generate(input_ids = inputs, streamer = text_streamer, max_new_tokens = 128,
                   use_cache = True, temperature = 1.5, min_p = 0.1)

# %% Cell 48
if False:
    # I highly do NOT suggest - use Unsloth if possible
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer
    model = AutoPeftModelForCausalLM.from_pretrained(
        "lora_model", # YOUR MODEL YOU USED FOR TRAINING
        load_in_4bit = load_in_4bit,
    )
    tokenizer = AutoTokenizer.from_pretrained("lora_model")

# %% Cell 50
# Merge to 16bit
if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_16bit",)
if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_16bit", token = "")

# Merge to 4bit
if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_4bit",)
if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_4bit", token = "")

# Just LoRA adapters
if False:
    model.save_pretrained("model")
    tokenizer.save_pretrained("model")
if False:
    model.push_to_hub("hf/model", token = "")
    tokenizer.push_to_hub("hf/model", token = "")

# %% Cell 52
# Save to 8bit Q8_0
if False: model.save_pretrained_gguf("model", tokenizer,)
# Remember to go to https://huggingface.co/settings/tokens for a token!
# And change hf to your username!
if False: model.push_to_hub_gguf("hf/model", tokenizer, token = "")

# Save to 16bit GGUF
if False: model.save_pretrained_gguf("model", tokenizer, quantization_method = "f16")
if False: model.push_to_hub_gguf("hf/model", tokenizer, quantization_method = "f16", token = "")

# Save to q4_k_m GGUF
if False: model.save_pretrained_gguf("model", tokenizer, quantization_method = "q4_k_m")
if False: model.push_to_hub_gguf("hf/model", tokenizer, quantization_method = "q4_k_m", token = "")

# Save to multiple GGUF options - much faster if you want multiple!
if False:
    model.push_to_hub_gguf(
        "hf/model", # Change hf to your username!
        tokenizer,
        quantization_method = ["q4_k_m", "q8_0", "q5_k_m",],
        token = "", # Get a token at https://huggingface.co/settings/tokens
    )
