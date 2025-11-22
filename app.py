import os
import subprocess
import requests
from io import BytesIO
from requests.auth import HTTPBasicAuth
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from PIL import Image
import pandas as pd
import faiss
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from sentence_transformers import SentenceTransformer
from sarvamai import SarvamAI

ACCOUNT_SID = ""
AUTH_TOKEN  = ""
SARVAM_KEY  = "sk_vbyrg83e_yArvXgZX7vSX7H32ZKg3NV16"
TARGET_LANG = "en-IN"
MODEL_PATH  = "best_skin_disease_model.pth"
CSV_FILE    = "clean_symptoms_extended_10k (2).csv"

app = Flask(__name__)

client = SarvamAI(api_subscription_key=SARVAM_KEY)

def get_sarvam_lang_code(text):
    if not text: return "en-IN"
    ch = text[0]
    if '\u0900' <= ch <= '\u097F': return "hi-IN"
    elif '\u0980' <= ch <= '\u09FF': return "bn-IN"
    elif '\u0A00' <= ch <= '\u0A7F': return "pa-IN"
    elif '\u0A80' <= ch <= '\u0AFF': return "gu-IN"
    elif '\u0B00' <= ch <= '\u0B7F': return "od-IN"
    elif '\u0B80' <= ch <= '\u0BFF': return "ta-IN"
    elif '\u0C00' <= ch <= '\u0C7F': return "te-IN"
    elif '\u0C80' <= ch <= '\u0CFF': return "kn-IN"
    elif '\u0D00' <= ch <= '\u0D7F': return "ml-IN"
    elif '\u0600' <= ch <= '\u06FF': return "ur-IN"
    elif '\u1C50' <= ch <= '\u1C7F': return "sat-IN"
    elif '\uABC0' <= ch <= '\uABFF': return "mni-IN"
    return "en-IN"

def translate_text(text, target_lang):
    src = get_sarvam_lang_code(text)
    if src == target_lang: return text
    try:
        resp = client.text.translate(
            input=text,
            source_language_code=src,
            target_language_code=target_lang,
            model="sarvam-translate:v1"
        )
        return str(resp)
    except Exception as e:
        print("Translation error:", e)
        return text

def translate_text(text, target_lang=TARGET_LANG):
    source_lang = get_sarvam_lang_code(text)
    if source_lang == target_lang:
        return text
    try:
        response = client.text.translate(
            input=text,
            source_language_code=source_lang,
            target_language_code=target_lang,
            model="sarvam-translate:v1"
        )
        return response.translated_text
    except Exception as e:
        print(f"❌ Translation error: {e}")
        return text

print("⚡ Loading symptom dataset...")
df = pd.read_csv(CSV_FILE)
symptom_texts = df["text"].tolist()
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
print("⚡ Encoding embeddings...")
symptom_emb = embed_model.encode(symptom_texts, convert_to_numpy=True)
index = faiss.IndexFlatL2(symptom_emb.shape[1])
index.add(symptom_emb)
print(f"✅ FAISS ready with {index.ntotal} vectors.")

def query_symptoms(user_query, top_k=3):
    q_emb = embed_model.encode([user_query], convert_to_numpy=True)
    D, I = index.search(q_emb, top_k*2)
    seen, results = set(), []
    for idx in I[0]:
        txt = symptom_texts[idx]
        if txt not in seen:
            results.append(txt)
            seen.add(txt)
        if len(results) >= top_k: break
    return results

def ask_llm(prompt):
    try:
        res = subprocess.run(
            ["ollama", "run", "gemma:2b"],
            input=prompt.encode(),
            capture_output=True
        )
        return res.stdout.decode(errors="ignore").strip()
    except Exception as e:
        return f"[LLM error] {e}"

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

def predict_image_from_bytes(image_bytes):
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = skin_model(img)
        _, pred = torch.max(out, 1)
    return class_names[pred.item()]

@app.route("/whatsapp", methods=["POST"])
def whatsapp_webhook():
    num_media = int(request.form.get("NumMedia", 0))
    incoming_msg = request.form.get("Body", "").strip()
    resp = MessagingResponse()

    if num_media > 0:
        media_url = request.form.get("MediaUrl0")
        r = requests.get(media_url, auth=HTTPBasicAuth(ACCOUNT_SID, AUTH_TOKEN))
        if r.status_code == 200:
            try:
                prediction = predict_image_from_bytes(r.content)
                reply = f"🩺 Skin disease prediction: {prediction}"
            except Exception as e:
                reply = f"❌ Error processing image: {e}"
        else:
            reply = f"❌ Failed to download image (status {r.status_code})."
        resp.message(reply)
        return str(resp)

    if incoming_msg:
        user_lang = get_sarvam_lang_code(incoming_msg)
        english_query = translate_text(incoming_msg, TARGET_LANG)

        context = "\n".join(query_symptoms(english_query))
        final_prompt = (f"User query: {english_query}\n\n"
                        f"Relevant medical info:\n{context}\n\nAnswer:")
        answer = ask_llm(final_prompt)

        if user_lang != TARGET_LANG:
            answer = translate_text(answer, user_lang)

        resp.message(answer)
    else:
        resp.message("Hi 👋 Send symptoms as text or send a skin photo.")

    return str(resp)

if __name__ == "__main__":
    print("🚀 Server running on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)