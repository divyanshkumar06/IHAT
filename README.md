# Medical Referral Processing Project

This project processes medical referral slips using OCR (Qwen-VL) and NER (Spark NLP).

## Prerequisites

Ensure you have the dependencies installed. It is recommended to use a virtual environment.

```bash
pip install -r requirements.txt
```

## Running the Pipeline

You can run the main pipeline script `main.py` by providing the path to a medical referral image.

```bash
python main.py --image path/to/your/image.jpg
```

This will output the extracted text and entities to `output.json` by default. You can specify a different output file:

```bash
python main.py --image path/to/your/image.jpg --output results.json
```

## Running Tests

To verify that the system is working correctly, you can run the test pipeline. This script creates a dummy image and processes it.

```bash
python test_pipeline.py
```

## Project Structure

- `main.py`: Main entry point for the pipeline.
- `ocr_engine.py`: Handles Optical Character Recognition.
- `ner_engine.py`: Handles Named Entity Recognition.
- `test_pipeline.py`: Test script to verify functionality.
- `requirements.txt`: Project dependencies.
