import os
import requests
from requests.auth import HTTPBasicAuth
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from io import BytesIO
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

# ================================
# 🔹 Flask app
app = Flask(__name__)

# ================================
# 🔹 Twilio credentials (replace with your own)
ACCOUNT_SID = ""  # your Twilio Account SID
AUTH_TOKEN = ""             # your Twilio Auth Token

# ================================
# 🔹 Load PyTorch model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = r"best_skin_disease_model.pth"
checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]

model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ================================
# 🔹 Prediction function
def predict_image_from_bytes(image_bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)
        predicted_class = class_names[pred.item()]

    return predicted_class

# ================================
# 🔹 WhatsApp webhook
@app.route("/whatsapp", methods=["POST"])
def whatsapp_webhook():
    num_media = int(request.form.get("NumMedia", 0))
    resp = MessagingResponse()

    if num_media > 0:
        media_url = request.form.get("MediaUrl0")

        # ✅ Download image using Twilio authentication
        response = requests.get(media_url, auth=HTTPBasicAuth(ACCOUNT_SID, AUTH_TOKEN))

        if response.status_code == 200:
            image_data = response.content

            # 🔹 Optional: save received image for debugging
            os.makedirs("downloads", exist_ok=True)
            debug_file = "downloads/received.jpg"
            with open(debug_file, "wb") as f:
                f.write(image_data)

            try:
                prediction = predict_image_from_bytes(image_data)
                reply = f"The predicted disease: {prediction}"
            except Exception as e:
                reply = f"❌ Error processing image: {e}"
        else:
            reply = f"❌ Failed to download image. Status: {response.status_code}"

    else:
        reply = "📸 Please send an image of the skin condition."

    resp.message(reply)
    return str(resp)

# ================================
# 🔹 Run Flask server
if __name__ == "__main__":
    app.run(port=5000, debug=True)