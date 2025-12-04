import argparse
import json
import os
from ocr_engine import OCREngine
from ner_engine import NEREngine

def main():
    parser = argparse.ArgumentParser(description="Medical Referral OCR & NER Pipeline")
    parser.add_argument("--image", required=True, help="Path to the medical referral image")
    parser.add_argument("--output", default="output.json", help="Path to save the output JSON")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode (no OCR model loaded)")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: Image file not found at {args.image}", flush=True)
        return

    # Initialize Engines
    print("Initializing engines...", flush=True)
    try:
        ocr = OCREngine(mock=args.mock)
        ner = NEREngine(mock=args.mock)
    except Exception as e:
        print(f"Failed to initialize engines: {e}", flush=True)
        return

    # Step 1: OCR
    print(f"Processing image: {args.image}", flush=True)
    try:
        extracted_text = ocr.extract_text(args.image)
        print("\n--- Extracted Text ---", flush=True)
        print(extracted_text, flush=True)
        print("----------------------\n", flush=True)
    except Exception as e:
        print(f"OCR failed: {e}", flush=True)
        return

    # Step 2: NER
    print("Extracting entities...", flush=True)
    try:
        entities = ner.extract_entities(extracted_text)
        print(f"Found {len(entities)} entities.", flush=True)
    except Exception as e:
        print(f"NER failed: {e}", flush=True)
        return

    # Step 3: Save Results
    result = {
        "image_path": args.image,
        "extracted_text": extracted_text,
        "entities": entities
    }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=4)
    
    print(f"Results saved to {args.output}", flush=True)

if __name__ == "__main__":
    main()
