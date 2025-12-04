

import torch
import json
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

try:
    import bitsandbytes
    BNB_AVAILABLE = True
except ImportError:
    BNB_AVAILABLE = False

class OCREngine:
    def __init__(self, model_name="Qwen/Qwen2-VL-2B-Instruct", mock=False):
        self.mock = mock
        if self.mock:
            print("OCR Engine initialized in MOCK MODE. No model loaded.", flush=True)
            return

        print(f"Loading OCR model: {model_name}...", flush=True)
        import transformers
        import accelerate
        print(f"Transformers version: {transformers.__version__}", flush=True)
        print(f"Accelerate version: {accelerate.__version__}", flush=True)
        if BNB_AVAILABLE:
            try:
                print(f"BitsAndBytes version: {bitsandbytes.__version__}", flush=True)
            except AttributeError:
                print("BitsAndBytes version: Unknown", flush=True)

        try:
            # Check if CUDA is available
            if torch.cuda.is_available():
                loaded = False
                if BNB_AVAILABLE:
                    print("CUDA detected and bitsandbytes found. Attempting 4-bit quantization...", flush=True)
                    try:
                        quantization_config = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=torch.float16,
                            bnb_4bit_quant_type="nf4"
                        )
                        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                            model_name,
                            quantization_config=quantization_config,
                            device_map="auto"
                        )
                        loaded = True
                    except Exception as e_bnb:
                        print(f"4-bit quantization failed: {e_bnb}. Falling back to float16...", flush=True)
                
                if not loaded:
                    print("Loading on GPU in float16...", flush=True)
                    self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                        model_name,
                        device_map="auto",
                        torch_dtype=torch.float16
                    )
            else:
                print("CUDA NOT detected. Loading on CPU (this will be slower)...", flush=True)
                self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model_name,
                    device_map="cpu",
                    torch_dtype=torch.float16
                )

            self.processor = AutoProcessor.from_pretrained(model_name)
            print("OCR model loaded successfully.", flush=True)
        except Exception as e:
            print(f"Failed to load OCR model: {e}", flush=True)
            raise e

    def extract_text(self, image_path):
        if self.mock:
            print(f"[MOCK] Extracting text from {image_path}", flush=True)
            return "Medical Referral\n\nPatient: John Doe\nDate: 2023-10-27\nReferred to: General Hospital\nReason: Persistent cough and fever."

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path,
                    },
                    {"type": "text", "text": "Extract all text from this medical referral slip. Be precise."},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=1024)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        return output_text[0]

    def extract_structured_data(self, image_path):
        if self.mock:
            print(f"[MOCK] Extracting structured data from {image_path}", flush=True)
            return json.dumps({
                "Patient Name": "John Doe",
                "Date": "2023-10-27",
                "Organization": "General Hospital",
                "Medicine": [
                    {"name": "Amoxicillin", "dosage": "500mg", "quantity": "2 strips"},
                    {"name": "Paracetamol", "dosage": "650mg", "quantity": "10 tablets"}
                ],
                "Disease": "Persistent cough and fever",
                "Medical Test": ["Blood Test", "X-Ray"]
            }, indent=4)

        prompt = """
        Extract the following information from the medical referral slip and return it as a valid JSON object with the following keys:
        - "Patient Name": The name of the patient. Capitalize the first letter of each name.
        - "Disease": The diagnosis or condition mentioned.
        - "Date": The date of the referral. Normalize to YYYY-MM-DD format if possible.
        - "Organization": The name of the hospital or clinic.
        - "Medicine": A list of medicines prescribed, including name, dosage, and quantity.
        - "Medical Test": A list of medical tests recommended.
        
        Return ONLY the JSON object. Do not include markdown formatting like ```json.
        """

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=1024)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        return output_text[0]

    def unload(self):
        if self.mock:
            return
        print("Unloading OCR model...", flush=True)
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'processor'):
            del self.processor
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        print("OCR model unloaded.", flush=True)

if __name__ == "__main__":
    # Test
    # ocr = OCREngine()
    # print(ocr.extract_text("path/to/test.jpg"))
    pass
