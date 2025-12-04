from ner_engine import NEREngine
import sys

with open("test_result.txt", "w") as f:
    f.write("Starting test...\n")

try:
    ner = NEREngine()
    text = "Medical Referral\n\nPatient: John Doe\nDate: 2023-10-27\nReferred to: General Hospital\nReason: Persistent cough and fever."
    entities = ner.extract_entities(text)
    
    with open("test_result.txt", "a") as f:
        f.write(f"SUCCESS. Entities: {entities}\n")
    print("SUCCESS", flush=True)

except Exception as e:
    with open("test_result.txt", "a") as f:
        f.write(f"FAILED. Error: {e}\n")
    print(f"FAILED: {e}", flush=True)
    sys.exit(1)
