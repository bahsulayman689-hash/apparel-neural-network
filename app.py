import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
import torchvision.transforms as transforms
import numpy as np
import time

# 1. Model Architecture definition
class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 32 * 7 * 7)
        return self.classifier(x)

LABELS = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

@st.cache_resource
def load_model():
    model = FashionCNN()
    model.load_state_dict(torch.load("fashion_mnist_cnn.pth", map_location=torch.device('cpu')))
    model.eval()
    return model

# ==========================================
# SESSION STATE MEMORY MATRICES (History tracking)
# ==========================================
if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# CUSTOM CSS FOR VIOLET SIDEBAR & AVATAR
# ==========================================
st.markdown(
    """
    <style>
        /* Target the sidebar container container */
        [data-testid="stSidebar"] {
            background-color: #6d28d9 !important; /* Deep Violet Hex */
            color: #ffffff !important;
        }
        /* Make all text labels inside sidebar white for readability */
        [data-testid="stSidebar"] p, 
        [data-testid="stSidebar"] h1, 
        [data-testid="stSidebar"] h2, 
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {
            color: #ffffff !important;
        }
        /* Customize radio button unselected circles */
        [data-testid="stSidebar"] div[role="radiogroup"] label {
            background-color: rgba(255, 255, 255, 0.1);
            padding: 8px 12px;
            border-radius: 6px;
            margin-bottom: 6px;
            transition: 0.2s;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: rgba(255, 255, 255, 0.2);
        }
        /* Avatar Placeholder Box Style */
        .avatar-container {
            display: flex;
            justify-content: center;
            margin-bottom: 15px;
        }
        .avatar-box {
            width: 100px;
            height: 100px;
            background-color: rgba(255, 255, 255, 0.2);
            border: 3px solid #ffffff;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# SIDEBAR & MENU CONFIGURATION
# ==========================================
st.sidebar.title("👨‍💻 Lead Developer")

# SVG Profile Avatar Placeholder Graphic
avatar_svg = """
<div class="avatar-container">
    <div class="avatar-box">
        <svg width="60" height="60" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
            <circle cx="12" cy="7" r="4"></circle>
        </svg>
    </div>
</div>
"""
st.sidebar.markdown(avatar_svg, unsafe_allow_html=True)

st.sidebar.center = st.sidebar.markdown("<h3 style='text-align: center; margin-top: 0;'>Sulayman</h3>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; font-style: italic; opacity: 0.9;'>Machine Learning Engineer</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

st.sidebar.markdown("### 🎮 Control Panel")
# Radio menu configuration
menu_selection = st.sidebar.radio(
    "Navigate Pages:",
    ["🧥 Image Classifier", "📊 Model Insights", "📂 Sample Gallery"]
)

st.sidebar.markdown("---")
st.sidebar.info("🤖 **Engine status:** Operational\n\n⚙ **Framework:** PyTorch Core Architecture")

# ==========================================
# PAGE 1: IMAGE CLASSIFIER LAYOUT
# ==========================================
if menu_selection == "🧥 Image Classifier":
    st.title("🧥 Fashion-MNIST Clothing Classifier")
    st.markdown("### Engineered by Sulayman Bah")
    st.write("Upload a custom photo of a garment or piece of footwear to run real-time classification inferences.")

    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Error: 'fashion_mnist_cnn.pth' not found in your directory. Run your training script first.")
        st.stop()

    uploaded_file = st.file_uploader("Choose an apparel photo...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image View", use_container_width=True)
        
        # Preprocessing block
        img_gray = ImageOps.grayscale(image)
        img_resized = img_gray.resize((28, 28))
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        img_tensor = transform(img_resized).unsqueeze(0)

        with torch.no_grad():
            outputs = model(img_tensor)
            # 1. Compute softmax across the category dimension (dim=1)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            
            # 2. Safely extract the highest index and its exact probability value
            top_class = torch.argmax(probabilities)
            top_prob = probabilities[top_class]
            
        st.subheader("Prediction Matrix Result")
        # 3. This will now extract the string correctly without errors!
        class_name = LABELS[top_class.item()]
        confidence = top_prob.item() * 100

        
        if confidence > 75:
            st.success(f"🎯 **Identified Object:** {class_name} ({confidence:.2f}% Confidence)")
        else:
            st.warning(f"⚠️ **Low Certainty Warning:** {class_name} ({confidence:.2f}% Confidence)")
            
        # Write calculation directly into interactive state log history
        timestamp = time.strftime("%H:%M:%S")
        # Prevent double adding duplicates if page re-renders
        if not st.session_state.history or st.session_state.history[0]["File Name"] != uploaded_file.name:
            st.session_state.history.insert(0, {
                "Timestamp": timestamp,
                "File Name": uploaded_file.name,
                "Prediction": class_name,
                "Confidence": f"{confidence:.1f}%"
            })

        st.write("### Output Vector Breakdown")
        chart_data = {LABELS[i]: float(probabilities[i]) for i in range(10)}
        st.bar_chart(chart_data)

    # Interactive History Tracker Interface Section
    st.markdown("---")
    st.subheader("🕒 Session Prediction History Log")
    if st.session_state.history:
        st.dataframe(st.session_state.history, use_container_width=True)
        if st.button("🧹 Clear Logs"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No inference history compiled yet. Upload files above to store execution data.")

# ==========================================
# PAGE 2: MODEL INSIGHTS
# ==========================================
elif menu_selection == "📊 Model Insights":
    st.title("📊 Architecture & Insights")
    st.write("Review the layers and parameters driving the underlying deep learning engine engineered by Sulayman.")
    
    st.markdown("""
    ### Neural Network Layers
    *   **Layer 1 (Conv2d):** Input channel 1 (Grayscale) ➡️ 16 output filters. Kernel size 3x3.
    *   **Layer 2 (MaxPool):** Downsampling stride matrix reducing features dimension window.
    *   **Layer 3 (Conv2d):** 16 channels input ➡️ 32 deep multi-dimensional feature extractors.
    *   **Layer 4 (Dense Layers):** Linear transformations compressing tensors down into **10 categorical output target bounds**.
    """)
    
    st.metric(label="Target Label Classes", value="10 Categories")
    st.metric(label="Target Dimensional Dimensions", value="28 x 28 Pixels (Grayscale)")

# ==========================================
# PAGE 3: SAMPLE GALLERY
# ==========================================
elif menu_selection == "📂 Sample Gallery":
    st.title("📂 Dataset Sample Inventory")
    st.write("Reference list of standard target item classifications the model is trained to recognize:")
    
    st.markdown("### Eligible Class Matrix Indices")
    cols = st.columns(2)
    with cols:
        st.markdown("- **0:** T-shirt/top\n- **1:** Trouser\n- **2:** Pullover\n- **3:** Dress\n- **4:** Coat")
    with cols:
        st.markdown("- **5:** Sandal\n- **6:** Shirt\n- **7:** Sneaker\n- **8:** Bag\n- **9:** Ankle boot")
