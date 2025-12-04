

import streamlit as st
import os
import torch
print(f"Streamlit Torch Version: {torch.__version__}")
print(f"Streamlit Torch CUDA: {torch.version.cuda}")

from PIL import Image
import json
import time


# Import engines
from ocr_engine import OCREngine
from ner_engine import NEREngine

st.set_page_config(page_title="Medical Referral Processor", layout="wide")

st.title("Medical Referral Processing Pipeline")
st.markdown("Upload a medical referral slip to extract text and entities.")

# Sidebar for configuration
st.sidebar.header("Configuration")
mock_mode = st.sidebar.checkbox("Mock Mode", value=False, help="Use dummy data for testing without loading heavy models.")

@st.cache_resource
def get_ocr_engine(mock):
    return OCREngine(mock=mock)

@st.cache_resource
def get_ner_engine(mock):
    return NEREngine(mock=mock)

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display Image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Referral Slip', use_column_width=True)
    
    # Save temp file
    temp_path = "temp_upload.jpg"
    if image.mode == 'RGBA':
        image = image.convert('RGB')
    image.save(temp_path)

    if st.button("Process Referral"):
        try:
            with st.status("Processing Document...", expanded=True) as status:
                
                # Step 1: OCR
                status.write("Step 1/3: Loading OCR Engine (Qwen2-VL)...")
                ocr = get_ocr_engine(mock_mode)
                
                status.write("Step 2/3: Performing Optical Character Recognition (OCR)...")
                raw_text = ocr.extract_text(temp_path)
                st.text_area("Extracted Text (OCR Output)", raw_text, height=200)
                
                # Step 2: NER
                status.write("Step 3/3: Loading NER Engine (Spark NLP)...")
                ner = get_ner_engine(mock_mode)
                
                status.write("Extracting Entities (NER)...")
                entities = ner.extract_entities(raw_text)
                
                status.update(label="Processing Complete!", state="complete", expanded=False)
            
            # Display Results
            st.subheader("Extracted Entities")
            if entities:
                st.dataframe(entities, use_container_width=True)
            else:
                st.info("No entities detected.")
            
        except Exception as e:
            st.error(f"Processing Failed: {e}")
            # st.stop() # Optional: stop execution if needed
        
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)
