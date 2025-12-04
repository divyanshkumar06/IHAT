import torch
from transformers import BitsAndBytesConfig, AutoModelForCausalLM

print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.version.cuda}")

try:
    import bitsandbytes as bnb
    print("bitsandbytes imported.")
    # Try to access something from bnb
    print(f"bnb.nn.Linear8bitLt: {bnb.nn.Linear8bitLt}")
except Exception as e:
    print(f"bitsandbytes import/access failed: {e}")

print("Testing BitsAndBytesConfig...")
try:
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16
    )
    print("BitsAndBytesConfig created successfully.")
except Exception as e:
    print(f"BitsAndBytesConfig failed: {e}")

print("Checking CUDA device...")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")
    t = torch.tensor([1.0]).cuda()
    print("Tensor on GPU:", t)
else:
    print("CUDA NOT AVAILABLE")
