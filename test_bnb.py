import torch
import torch
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

try:
    import bitsandbytes as bnb
    print("bitsandbytes imported successfully")
except ImportError as e:
    print(f"bitsandbytes import failed: {e}")

try:
    linear = torch.nn.Linear(10, 10).cuda()
    print("Linear layer created on GPU")
except Exception as e:
    print(f"GPU tensor creation failed: {e}")
