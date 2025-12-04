import torch
import bitsandbytes as bnb
import os

print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")

print(f"BnB File: {bnb.__file__}")

try:
    print("Testing Linear8bitLt...")
    layer = bnb.nn.Linear8bitLt(10, 10, has_fp16_weights=False, threshold=6.0)
    layer = layer.to("cuda")
    x = torch.randn(10, 10).to("cuda")
    y = layer(x)
    print("BnB Success!")
except Exception as e:
    print(f"BnB Failed: {e}")
    import traceback
    traceback.print_exc()
