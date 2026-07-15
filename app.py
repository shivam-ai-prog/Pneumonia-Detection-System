import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --------------------------
# 1️⃣ Device
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# 2️⃣ Rebuild Model EXACTLY Same As Training
# --------------------------
@st.cache_resource
def load_model():
    model = models.densenet121(pretrained=False)

    model.classifier = nn.Sequential(
        nn.Linear(1024,1024),
        nn.ReLU(),
        nn.Dropout(0.4),

        nn.Linear(1024,128),
        nn.ReLU(),
        nn.Dropout(0.4),

        nn.Linear(128,64),
        nn.ReLU(),
        nn.Dropout(0.4),

        nn.Linear(64,2)
    )

    model.load_state_dict(torch.load("best_model (2).pth", map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

# --------------------------
# 3️⃣ Image Transform (USE SAME AS TRAINING)
# --------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5,0.5,0.5],
        std=[0.5,0.5,0.5]
    )
])

# --------------------------
# 4️⃣ Streamlit UI
# --------------------------
st.title("🩺 Pneumonia Detection System")
st.write("Upload a Chest X-ray image to detect Pneumonia")

uploaded_file = st.file_uploader("Choose X-ray image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray",width=250)

    image_tensor = transform(image).unsqueeze(0).to(device)

    with st.spinner("Analyzing Image..."):
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)

    classes = ["NORMAL", "PNEUMONIA"]
    result = classes[predicted.item()]

    st.success(f"Prediction: {result}")
    st.write(f"Confidence: {confidence.item()*100:.2f}%")