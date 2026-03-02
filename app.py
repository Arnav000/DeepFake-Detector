import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
import sys
import os

# Add src to path so we can import model
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from model import DeepfakeDetector

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Deepfake Detection Sandbox",
    page_icon="🤖",
    layout="centered"
)

# --- MODEL LOADING ---
@st.cache_resource # Cache the model so it doesn't reload on every UI interaction
def load_model():
    model = DeepfakeDetector(pretrained=False) # Base architecture
    model.eval() # Set to evaluation mode (disable dropout)
    
    # In a real scenario, you would load your trained weights here:
    try:
        # Load the newly trained weights! Since we're just predicting, map it to CPU so it runs anywhere
        model.load_state_dict(torch.load("best_deepfake_model.pth", map_location=torch.device('cpu'), weights_only=True))
    except FileNotFoundError:
        st.warning("No trained model weights found! Using untrained base model for demonstration.")
    return model

model = load_model()

# --- IMAGE PREPROCESSING ---
def process_image(img):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0) # Add batch dimension

# --- UI LAYOUT ---
st.title("🛡️ Deepfake Detection Engine")
st.markdown("""
Welcome to the intuitive deepfake detector! 
Upload an image below, and our neural network will analyze it for manipulation artifacts.
""")

st.divider()

# Drag and Drop Uploader
uploaded_file = st.file_uploader("Drag and drop an image here...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Display the Image
    col1, col2 = st.columns(2)
    
    image = Image.open(uploaded_file).convert("RGB")
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    # 2. Run Inference
    with st.spinner("Analyzing image features..."):
        input_tensor = process_image(image)
        with torch.no_grad():
            prediction_prob = model(input_tensor).item() # Get probability (0 to 1)
            
    # 3. Display Results
    with col2:
        st.subheader("Analysis Results:")
        
        # 0 is Real, 1 is Fake (based on our earlier architecture decision)
        if prediction_prob > 0.5:
            st.error("⚠️ **FAKE DETECTED**")
            confidence = prediction_prob * 100
        else:
            st.success("✅ **REAL IMAGE**")
            confidence = (1 - prediction_prob) * 100
            
        st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
        st.progress(prediction_prob, text="Probability of Manipulation")
        
        st.markdown("---")

st.sidebar.info("This application uses **Transfer Learning** (ResNet50) built with PyTorch to analyze facial features and structural inconsistencies.")
