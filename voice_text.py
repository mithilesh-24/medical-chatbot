import os
import requests
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from twilio.rest import Client
from sarvamai import SarvamAI

# 🔑 Keys (replace with your own)
ACCOUNT_SID = ""
AUTH_TOKEN  = ""
SARVAM_KEY  = "sk_bccisajw_m2OyjOWKKMBWTuZa5FbGEWcj"
TWILIO_WHATSAPP_NUMBER = "whatsapp:+14155238886"

app = Flask(__name__)
client = Client(ACCOUNT_SID, AUTH_TOKEN)
sarvam_client = SarvamAI(api_subscription_key=SARVAM_KEY)


def transcribe_and_translate(media_url: str) -> str:
    try:
        # 1️⃣ Download voice note from Twilio
        r = requests.get(media_url, auth=(ACCOUNT_SID, AUTH_TOKEN))
        if r.status_code != 200:
            return f"❌ Failed to download audio. Status: {r.status_code}"
        audio_data = r.content

        # 2️⃣ Transcribe with Sarvam (detects language automatically)
        stt = sarvam_client.speech_to_text.transcribe(
            file=audio_data,
            model="saarika:v2.5"
        )

        # Safely extract transcript and detected language
        transcript = (
            getattr(stt, "transcript", None)
            or getattr(stt, "text", None)
            or (stt.data.get("transcript") if hasattr(stt, "data") else None)
        )
        lang_code = (
            getattr(stt, "language_code", None)
            or (stt.data.get("language_code") if hasattr(stt, "data") else None)
        )

        if not transcript:
            return "❌ Could not extract transcript."
        if not lang_code:
            lang_code = "en-IN"  # fallback

        # 3️⃣ Translate to English
        translation = sarvam_client.text.translate(
            input=transcript,
            source_language_code=lang_code,   # <-- detected automatically
            target_language_code="en-IN",
            model="sarvam-translate:v1"
        )

        # Extract translated text
        translated_text = (
            getattr(translation, "translated_text", None)
            or (translation.data.get("translated_text") if hasattr(translation, "data") else None)
        )
        if not translated_text:
            translated_text = str(translation)

        return f"Original ({lang_code}): {transcript}\nEnglish: {translated_text}"

    except Exception as e:
        return f"❌ Error: {e}"


@app.route("/whatsapp", methods=["POST"])
def whatsapp_voice():
    resp = MessagingResponse()
    num_media = int(request.form.get("NumMedia", 0))

    if num_media > 0:
        media_url = request.form.get("MediaUrl0")
        output = transcribe_and_translate(media_url)
        resp.message(f"🌐 Voice Translation:\n{output}")
    else:
        resp.message("🎙 Please send a *voice note* in any Indian language.")

    return str(resp)


if __name__ == "__main__":
    print("🚀 WhatsApp Voice Bot running on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
