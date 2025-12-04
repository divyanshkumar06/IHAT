import torch
from transformers import Qwen2VLForConditionalGeneration, BitsAndBytesConfig
import sys

print("Starting minimal load test...", flush=True)

model_name = "Qwen/Qwen2-VL-2B-Instruct"

try:
    import bitsandbytes
    print("bitsandbytes imported.", flush=True)
except ImportError:
    print("bitsandbytes NOT found.", flush=True)
    sys.exit(1)

if not torch.cuda.is_available():
    print("CUDA not available.", flush=True)
    sys.exit(1)

print("Creating config...", flush=True)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)

print("Loading model with offload...", flush=True)
try:
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto", # Allow offload
        low_cpu_mem_usage=True,
        offload_folder="offload"
    )
    print("Model loaded successfully!", flush=True)
except Exception as e:
    print(f"Model load failed: {e}", flush=True)
