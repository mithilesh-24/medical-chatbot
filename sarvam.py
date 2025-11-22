import os
import subprocess
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from sarvamai import SarvamAI

# ------------------------- Sarvam Setup -------------------------
SARVAM_KEY = "sk_vbyrg83e_yArvXgZX7vSX7H32ZKg3NV16"
client = SarvamAI(api_subscription_key=SARVAM_KEY)
TARGET_LANG = "en-IN"  # Always translate to English for model

def get_sarvam_lang_code(text):
    first_char = text[0]
    if '\u0900' <= first_char <= '\u097F': return "hi-IN"
    elif '\u0980' <= first_char <= '\u09FF': return "bn-IN"
    elif '\u0A00' <= first_char <= '\u0A7F': return "pa-IN"
    elif '\u0A80' <= first_char <= '\u0AFF': return "gu-IN"
    elif '\u0B00' <= first_char <= '\u0B7F': return "od-IN"
    elif '\u0B80' <= first_char <= '\u0BFF': return "ta-IN"
    elif '\u0C00' <= first_char <= '\u0C7F': return "te-IN"
    elif '\u0C80' <= first_char <= '\u0CFF': return "kn-IN"
    elif '\u0D00' <= first_char <= '\u0D7F': return "ml-IN"
    elif '\u0600' <= first_char <= '\u06FF': return "ur-IN"
    elif '\u1C50' <= first_char <= '\u1C7F': return "sat-IN"
    elif '\uABC0' <= first_char <= '\uABFF': return "mni-IN"
    else: return "en-IN"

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
        return str(response)
    except Exception as e:
        print(f"❌ Translation error: {e}")
        return text

# ------------------------- Load dataset -------------------------
CSV_FILE = "clean_symptoms_extended_10k (2).csv"
df = pd.read_csv(CSV_FILE)
print(f"✅ Loaded {len(df)} records from dataset.")

# ------------------------- Embeddings + FAISS -------------------------
print("⚡ Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("⚡ Generating embeddings...")
embeddings = model.encode(df["text"].tolist(), convert_to_numpy=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print(f"✅ FAISS index built with {index.ntotal} vectors.")

# ------------------------- Retrieval function -------------------------
def query_symptoms(user_query, top_k=3):
    query_embedding = model.encode([user_query], convert_to_numpy=True)
    D, I = index.search(query_embedding, top_k * 2)

    seen = set()
    retrieved_texts = []

    for idx in I[0]:
        text = df.iloc[idx]["text"]
        if text not in seen:
            retrieved_texts.append(text)
            seen.add(text)
        if len(retrieved_texts) >= top_k:
            break
    return retrieved_texts

# ------------------------- LLM function -------------------------
def ask_llm(prompt):
    try:
        print("⚡ Sending prompt to Ollama...")
        result = subprocess.run(
            ["ollama", "run", "gemma:2b"],
            input=prompt.encode("utf-8"),
            capture_output=True
        )
        return result.stdout.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"[Error calling Ollama] {e}"

# ------------------------- Flask App -------------------------
app = Flask(__name__)

@app.route("/whatsapp", methods=["POST"])
def whatsapp_reply():
    incoming_msg = request.form.get("Body")
    print(f"[WhatsApp User]: {incoming_msg}")

    # Detect language and translate to English
    user_lang = get_sarvam_lang_code(incoming_msg)
    english_query = translate_text(incoming_msg, TARGET_LANG)

    # RAG pipeline
    results = query_symptoms(english_query)
    context = "\n".join(results)
    final_prompt = f"User query: {english_query}\n\nRelevant medical info:\n{context}\n\nAnswer:"
    llm_response = ask_llm(final_prompt).strip()

    # Translate response back to user language if not English
    if user_lang != TARGET_LANG:
        llm_response = translate_text(llm_response, target_lang=user_lang)

    # Reply via WhatsApp
    resp = MessagingResponse()
    resp.message(llm_response)
    return str(resp)


if __name__ == "__main__":
    print("🚀 Starting Flask server on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)