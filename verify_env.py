import torch
import sys

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")

try:
    import bitsandbytes as bnb
    print(f"bitsandbytes: {bnb.__version__}")
    print("bitsandbytes imported successfully!")
except ImportError as e:
    print(f"bitsandbytes FAILED to import: {e}")
except Exception as e:
    print(f"bitsandbytes error: {e}")
