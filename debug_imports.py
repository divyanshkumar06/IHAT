import sys
print("Starting imports...", flush=True)

try:
    print("Importing torch...", flush=True)
    import torch
    print("torch imported.", flush=True)
except Exception as e:
    print(f"Error importing torch: {e}", flush=True)

try:
    print("Importing transformers...", flush=True)
    import transformers
    print("transformers imported.", flush=True)
except Exception as e:
    print(f"Error importing transformers: {e}", flush=True)

try:
    print("Importing sparknlp...", flush=True)
    import sparknlp
    print("sparknlp imported.", flush=True)
except Exception as e:
    print(f"Error importing sparknlp: {e}", flush=True)

print("Imports finished.", flush=True)
