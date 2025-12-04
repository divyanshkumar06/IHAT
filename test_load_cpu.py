import torch
from transformers import Qwen2VLForConditionalGeneration
import os

print("Starting load test (CPU)...")
try:
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        device_map="cpu",
        low_cpu_mem_usage=True,
        torch_dtype=torch.float32 # Use float32 for CPU to be safe
    )
    print("Model loaded successfully on CPU!")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
