from ocr_engine import OCREngine
import torch

print("Starting OCR Engine Test...")
try:
    ocr = OCREngine()
    print("OCR Engine initialized successfully.")
    # Test extraction on dummy image if possible, or just init
except Exception as e:
    print(f"OCR Engine initialization failed: {e}")
