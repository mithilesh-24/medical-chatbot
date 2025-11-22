import os
import time
import threading
import subprocess
from io import BytesIO

import requests
from requests.auth import HTTPBasicAuth
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from twilio.rest import Client
from PIL import Image
import pandas as pd
import faiss
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from sentence_transformers import SentenceTransformer
import mysql.connector
from sarvamai import SarvamAI

# ============================================================
# 🔑 Keys & Config  (replace with your own!)
ACCOUNT_SID = ""
AUTH_TOKEN  = ""
TWILIO_WHATSAPP_NUMBER = "whatsapp:+14155238886"

SARVAM_KEY  = "sk_vbyrg83e_yArvXgZX7vSX7H32ZKg3NV16"
TARGET_LANG = "en"
MODEL_PATH  = "best_skin_disease_model.pth"
CSV_FILE    = "clean_symptoms_extended_10k (2).csv"
DB_NAME     = "chatbotvac"

RECIPIENTS = [
    "whatsapp:+919677817623",
    "whatsapp:+918825830004",
    "whatsapp:+919487478557",
    "whatsapp:+918825806565",
    "whatsapp:+919360517234"
]
# ============================================================

app = Flask(__name__)
client = Client(ACCOUNT_SID, AUTH_TOKEN)
sarvam_client = SarvamAI(api_subscription_key=SARVAM_KEY)

# ================== SarvamAI Translation ====================
def get_sarvam_lang_code(text: str) -> str:
    if not text:
        return "en"
    ch = text[0]
    if '\u0900' <= ch <= '\u097F': return "hi"
    elif '\u0980' <= ch <= '\u09FF': return "bn"
    elif '\u0A00' <= ch <= '\u0A7F': return "pa"
    elif '\u0A80' <= ch <= '\u0AFF': return "gu"
    elif '\u0B00' <= ch <= '\u0B7F': return "od"
    elif '\u0B80' <= ch <= '\u0BFF': return "ta"
    elif '\u0C00' <= ch <= '\u0C7F': return "te"
    elif '\u0C80' <= ch <= '\u0CFF': return "kn"
    elif '\u0D00' <= ch <= '\u0D7F': return "ml"
    elif '\u0600' <= ch <= '\u06FF': return "ur"
    elif '\u1C50' <= ch <= '\u1C7F': return "sat"
    elif '\uABC0' <= ch <= '\uABFF': return "mni"
    return "en"

def translate_text(text: str, target_lang: str = TARGET_LANG) -> str:
    source_lang = get_sarvam_lang_code(text)
    if source_lang == target_lang:
        return text
    try:
        resp = sarvam_client.text.translate(
            input=text,
            source_language_code=source_lang + "-IN",
            target_language_code=target_lang + "-IN",
            model="sarvam-translate:v1"
        )
        return resp.translated_text
    except Exception as e:
        print(f"❌ Translation error: {e}")
        return text

# ================== Load Symptom Dataset & FAISS =============
print("⚡ Loading symptom dataset...")
df = pd.read_csv(CSV_FILE)
symptom_texts = df["text"].tolist()
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
print("⚡ Encoding embeddings...")
symptom_emb = embed_model.encode(symptom_texts, convert_to_numpy=True)
index = faiss.IndexFlatL2(symptom_emb.shape[1])
index.add(symptom_emb)
print(f"✅ FAISS ready with {index.ntotal} vectors.")

def query_symptoms(user_query: str, top_k: int = 3):
    q_emb = embed_model.encode([user_query], convert_to_numpy=True)
    D, I = index.search(q_emb, top_k * 2)
    seen, results = set(), []
    for idx in I[0]:
        txt = symptom_texts[idx]
        if txt not in seen:
            results.append(txt)
            seen.add(txt)
        if len(results) >= top_k:
            break
    return results

def ask_llm(prompt: str) -> str:
    try:
        res = subprocess.run(
            ["ollama", "run", "gemma:2b"],
            input=prompt.encode(),
            capture_output=True
        )
        return res.stdout.decode(errors="ignore").strip()
    except Exception as e:
        return f"[LLM error] {e}"

# ================== PyTorch Skin Model =======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]

skin_model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
skin_model.fc = nn.Linear(skin_model.fc.in_features, len(class_names))
skin_model.load_state_dict(checkpoint["model_state_dict"])
skin_model = skin_model.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# 🔹 Disease descriptions (9 diseases only)
disease_descriptions = {
    "Atopic Dermatitis": "Chronic skin inflammation.\nCauses itching and redness.\nCommon in children and adults.",
    "Basal Cell Carcinoma": "Slow-growing skin cancer.\nArises from basal cells.\nUsually treatable if caught early.",
    "Benign Keratosis-like Lesions": "Non-cancerous growths.\nAppear as scaly or warty patches.\nUsually harmless but may grow.",
    "Eczema": "Inflammatory skin condition.\nRed, itchy, and dry patches.\nTriggers include allergies and irritants.",
    "Melanocytic Nevi": "Commonly known as moles.\nUsually brown or black spots.\nGenerally harmless but monitor changes.",
    "Melanoma": "Serious skin cancer.\nDevelops from melanocytes.\nEarly detection is crucial for survival.",
    "Seborrheic Keratoses": "Benign waxy skin growths.\nAppear in older adults.\nTypically brown or black, rough texture.",
    "Tinea": "Fungal infection like ringworm.\nCauses itchy, red, circular rashes.\nCan affect skin, scalp, or nails.",
    "Warts": "Viral skin growths.\nCaused by human papillomavirus.\nCommon on hands, feet, and fingers."
}

def predict_image_from_bytes(image_bytes):
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = skin_model(img)
        _, pred = torch.max(out, 1)
    predicted_class = class_names[pred.item()]
    description = disease_descriptions.get(predicted_class, "Description not available.")
    return predicted_class, description

# ================== WhatsApp Webhook ==========================
@app.route("/whatsapp", methods=["POST"])
def whatsapp_webhook():
    num_media = int(request.form.get("NumMedia", 0))
    incoming_msg = request.form.get("Body", "").strip()
    resp = MessagingResponse()

    # ---------- Image Message ----------
    if num_media > 0:
        media_url = request.form.get("MediaUrl0")
        try:
            # Download image using Twilio credentials
            r = requests.get(media_url, auth=(ACCOUNT_SID, AUTH_TOKEN))

            if r.status_code == 200:
                # Optional: save locally for debugging
                os.makedirs("downloads", exist_ok=True)
                with open("downloads/received.jpg", "wb") as f:
                    f.write(r.content)

                # 🔹 Predict disease
                prediction, description = predict_image_from_bytes(r.content)

               # Detect user language
                user_lang = get_sarvam_lang_code(incoming_msg)

                # Translate labels
                prediction_label = translate_text("Skin disease prediction:", user_lang)
                description_label = translate_text("Description:", user_lang)

                # Translate disease name + description if needed
                if user_lang != "en":
                    # Disease name translation + English in brackets
                    prediction_translated = translate_text(prediction, user_lang)
                    
                    # Description line-by-line
                    description_lines = description.split("\n")
                    description_translated_lines = [translate_text(line, user_lang) for line in description_lines]
                    description_translated = "\n".join(description_translated_lines)
                    
                    prediction = f"{prediction_translated} ({prediction})"
                    description = description_translated

                # Build the reply fully in user language
                reply = f"🩺 {prediction_label} {prediction}\n💡 {description_label} {description}"


            else:
                reply = f"❌ Failed to download image. Status code: {r.status_code}"

        except Exception as e:
            reply = f"❌ Error fetching image: {e}"

        resp.message(reply)
        return str(resp)


    # ---------- Text Message ----------
    if incoming_msg:
        user_lang = get_sarvam_lang_code(incoming_msg)
        msg_lower = incoming_msg.lower()

        greetings = ["hi", "hello", "hey", "hola", "namaste",
                     "வணக்கம்", "नमस्ते", "হ্যালো", "مرحبا", "bonjour"]

        if msg_lower in greetings:
            greeting_msg = ("👋 Hello! I’m your Health Assistant bot.\n\n"
                            "- 📝 Send me symptoms for medical info\n"
                            "- 📸 Send a skin photo for AI prediction\n"
                            "- Just chat casually with me")
            if user_lang != "en":
                greeting_msg = translate_text(greeting_msg, user_lang)
            resp.message(greeting_msg)
            return str(resp)

        english_query = translate_text(incoming_msg, "en")
        context = "\n".join(query_symptoms(english_query))
        if context.strip():
            final_prompt = (f"User query: {english_query}\n\n"
                            f"Relevant medical info:\n{context}\n\nAnswer:")
        else:
            final_prompt = f"User query: {english_query}\n\nAnswer conversationally:"

        answer = ask_llm(final_prompt)
        if user_lang != "en":
            answer = translate_text(answer, user_lang)

        resp.message(answer)
    else:
        resp.message("👋 Hi! Send symptoms as text or a skin photo for analysis.")

    return str(resp)


# ================== Awareness Broadcaster =====================
def send_awareness_message():
    try:
        connection = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            database=DB_NAME
        )
        cursor = connection.cursor(dictionary=True)
        cursor.execute("""
            SELECT d.name, dc.total_cases, d.description, d.prevention
            FROM disease_cases dc
            JOIN diseases d ON dc.disease_id = d.disease_id
            ORDER BY dc.total_cases DESC
            LIMIT 3
        """)
        rows = cursor.fetchall()
        cursor.close()
        connection.close()

        if not rows:
            print("⚠️ No disease data found.")
            return

        msg = "📢 Disease Awareness Alert\n\n"
        for d in rows:
            msg += f"🦠 {d['name']} ({d['total_cases']} cases)\n"
            msg += f"Description: {d['description']}\n"
            msg += f"Prevention: {d['prevention']}\n\n"

        for to_number in RECIPIENTS:
            try:
                sent = client.messages.create(
                    from_=TWILIO_WHATSAPP_NUMBER,
                    body=msg,
                    to=to_number
                )
                print(f"✅ Message sent to {to_number}: SID {sent.sid}")
            except Exception as e:
                print(f"❌ Failed to send to {to_number}: {e}")
    except mysql.connector.Error as err:
        print("Database error:", err)

def schedule_awareness(interval_sec=600):
    while True:
        send_awareness_message()
        print("⏳ Waiting before next broadcast...\n")
        time.sleep(interval_sec)

# ================== Run Server & Scheduler ====================
if __name__ == "__main__":
    threading.Thread(target=schedule_awareness, daemon=True).start()
    print("🚀 WhatsApp Chatbot running on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
