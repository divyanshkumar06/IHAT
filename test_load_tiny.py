import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Starting load test (Tiny Model)...")
try:
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    print("Tiny Model loaded successfully!")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
