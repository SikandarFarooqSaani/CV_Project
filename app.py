import ssl
# 1. FIX SSL CERTIFICATE ISSUE (Crucial for Cloud Deployment)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

import streamlit as st
from PIL import Image
import numpy as np
import easyocr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================
# 2. MODEL LOADING FROM HUGGING FACE
# ============================================

@st.cache_resource
def load_ocr_model():
    # 'gpu=False' is required for free Cloud tiers (Streamlit Cloud/Hugging Face Spaces)
    return easyocr.Reader(['en'], gpu=False)

@st.cache_resource
def load_bert_model():
    # --- UPDATED TO USE YOUR HUGGING FACE MODEL ---
    model_id = "SikandarFarooqSaani/bert-fake-news-detecto"
    
    print(f"Downloading model from: {model_id}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        return tokenizer, model
    except Exception as e:
        st.error(f"Error loading model from Hugging Face: {e}")
        st.stop()

# Load models
ocr_reader = load_ocr_model()
tokenizer, model = load_bert_model()

# ============================================
# 3. PREDICTION LOGIC
# ============================================

def process_image(image):
    image_np = np.array(image)
    results = ocr_reader.readtext(image_np, detail=0)
    return " ".join(results)

def predict_news(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    confidence, predicted_class = torch.max(probs, dim=-1)
    return predicted_class.item() == 1, confidence.item() * 100

# ============================================
# 4. USER INTERFACE
# ============================================

st.title("📰 Fake News Detector (Live)")
st.write("Upload a news screenshot. The AI will extract text and analyze it using BERT.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    if st.button("Analyze Authenticity"):
        with st.spinner("Processing... (This may take a moment)"):
            extracted_text = process_image(image)
            
            if len(extracted_text.strip()) < 5:
                st.warning("⚠️ No clear text found.")
            else:
                st.info(f"**Extracted Text:** {extracted_text}")
                is_fake, confidence = predict_news(extracted_text)
                
                st.divider()
                if is_fake:
                    st.error(f"🚨 **POTENTIAL FAKE NEWS** ({confidence:.1f}%)")
                else:
                    st.success(f"✅ **LIKELY REAL NEWS** ({confidence:.1f}%)")