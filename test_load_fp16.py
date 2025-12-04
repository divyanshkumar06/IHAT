import torch
from transformers import Qwen2VLForConditionalGeneration
import os

print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")

print("Starting load test (FP16)...")
try:
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        device_map="cuda",
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        force_download=True
    )
    print("Model loaded successfully in FP16!")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
