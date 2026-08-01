
# 🧥 Fashion-MNIST Clothing Classifier Dashboard

An interactive, multi-page computer vision dashboard engineered to run real-time inference on the classic Fashion-MNIST dataset. Powered by a custom PyTorch Convolutional Neural Network (CNN) architecture and deployed via Streamlit.

## 🚀 Live Application
Check out the live interactive application here: **[https://apparel-neural-network-bah-2006.streamlit.app/]**

---

## 👨‍💻 Developed By
* **Lead Engineer:** Sulayman
* **Role:** Machine Learning Engineer

---

## 🎨 Application Features
* **Real-Time Image Classification:** Upload images of garments or footwear (JPG/PNG) to instantly identify product categories.
* **Dynamic Analytics & Charts:** Visual breakdown of the model's confidence distribution output vectors using live interactive bar graphs.
* **Persistent In-Session Logs:** An automated tracking table that logs your inference history, confidence rates, and timestamps during your session.
* **Polished Custom UI:** A customized, high-contrast violet sidebar theme featuring a clean engineer avatar placeholder box.

---

## 📊 Neural Network Architecture
The baseline engine is a deep Convolutional Neural Network (CNN) built entirely from scratch in PyTorch:
* **Layer 1 (Conv2d):** Input channel 1 (Grayscale) ➡️ 16 output filters. Kernel size 3x3.
* **Layer 2 (MaxPool2d):** 2x2 Downsampling window matrix for structural feature compression.
* **Layer 3 (Conv2d):** 16 channels input ➡️ 32 deep multi-dimensional feature extractors.
* **Layer 4 (Linear / Dense):** Fully connected feature flattening to compress extraction weights into **10 distinct target classes**.

### 🏷️ Target Item Target Labels
The classifier is trained on the 10 core Fashion-MNIST dataset categories:
`0: T-shirt/top` | `1: Trouser` | `2: Pullover` | `3: Dress` | `4: Coat` | `5: Sandal` | `6: Shirt` | `7: Sneaker` | `8: Bag` | `9: Ankle boot`

---

## 📂 Project Repository Structure
```text
├── app.py                  # Core Multi-Page Streamlit App with custom UI CSS
├── fashion_mnist_cnn.pth   # Saved trained PyTorch CNN weights file
├── requirements.txt         # Dependencies list for Streamlit Cloud automated building
└── README.md                # Project documentation and engineering overview
```

---

## 🛠️ Local Installation & Setup

If you want to pull this project locally onto your computer, follow these configuration setups:

1. **Clone the repository:**
   ```bash
   git clone https://github.com[Your GitHub Username]/[Your Repository Name].git
   cd [Your Repository Name]
   ```

2. **Install required production libraries:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify weights & run the web server platform:**
   Ensure `fashion_mnist_cnn.pth` sits inside the workspace folder, then boot the interface tracker:
   ```bash
   streamlit run app.py
   ```

---

## 🧰 Technologies Implemented
* **Core Language:** Python
* **Deep Learning Engine:** PyTorch Core Framework
* **Computer Vision Processing:** Torchvision & Pillow (PIL)
* **Web UI Framework:** Streamlit Dashboard Architecture & Native HTML/CSS Injection
* **Data Visualization:** Numpy Vector Operations

