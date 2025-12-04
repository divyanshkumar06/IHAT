import os
from PIL import Image, ImageDraw, ImageFont
from ocr_engine import OCREngine
from ner_engine import NEREngine

def create_dummy_image(path):
    img = Image.new('RGB', (800, 600), color = (255, 255, 255))
    d = ImageDraw.Draw(img)
    # Basic text simulation
    text = "Medical Referral\n\nPatient: John Doe\nDate: 2023-10-27\nReferred to: General Hospital\nReason: Persistent cough and fever."
    
    # Try to load a default font, otherwise use default
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except IOError:
        font = ImageFont.load_default()

    d.text((50, 50), text, fill=(0, 0, 0), font=font)
    img.save(path)
    print(f"Dummy image created at {path}", flush=True)

def test_pipeline():
    image_path = "test_referral.jpg"
    create_dummy_image(image_path)

    print("Testing OCR Engine...", flush=True)
    ocr = OCREngine()
    text = ocr.extract_text(image_path)
    print(f"OCR Output: {text[:100]}...", flush=True)
    assert "John Doe" in text or "John" in text, "OCR failed to capture patient name"

    print("Testing NER Engine...", flush=True)
    ner = NEREngine()
    entities = ner.extract_entities(text)
    print("NER Entities:", entities, flush=True)
    
    # Check if we found a PERSON (John Doe)
    found_person = any(e['label'] == 'PER' for e in entities)
    if not found_person:
        print("Warning: No PERSON entity found. Check NER model performance.", flush=True)
    else:
        print("Success: PERSON entity found.", flush=True)

    print("Test Complete.", flush=True)

if __name__ == "__main__":
    test_pipeline()
