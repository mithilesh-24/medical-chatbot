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

# ================== Transcribe + Translate + TTS ==================
def process_voice(media_url: str):
    try:
        # 1️⃣ Download voice from Twilio
        r = requests.get(media_url, auth=(ACCOUNT_SID, AUTH_TOKEN))
        if r.status_code != 200:
            return None, f"❌ Failed to download audio. Status: {r.status_code}", None
        audio_data = r.content

        # 2️⃣ Transcribe with Sarvam
        stt = sarvam_client.speech_to_text.transcribe(
            file=audio_data,
            model="saarika:v2.5"
        )

        # Extract transcript and detected language
        transcript = getattr(stt, "transcript", None) or getattr(stt, "text", None) or (stt.data.get("transcript") if hasattr(stt, "data") else None)
        user_lang = getattr(stt, "language_code", None) or (stt.data.get("language_code") if hasattr(stt, "data") else "en-IN")

        if not transcript:
            return None, "❌ Could not extract transcript.", user_lang

        # 3️⃣ Translate to English
        translation = sarvam_client.text.translate(
            input=transcript,
            source_language_code=user_lang,
            target_language_code="en-IN",
            model="sarvam-translate:v1"
        )
        english_text = getattr(translation, "translated_text", None) or (translation.data.get("translated_text") if hasattr(translation, "data") else str(translation))

        # 4️⃣ Convert English back to user language audio
        tts_request = {
            "text": english_text,
            "language_code": user_lang,
            "model": "bulbul:v2",
            "format": "mp3"
        }
        tts_response = sarvam_client.text_to_speech.convert(tts_request)

        audio_bytes = getattr(tts_response, "audio", None) or getattr(tts_response, "audio_data", None)

        return transcript, english_text, audio_bytes

    except Exception as e:
        return None, f"⚠ Error: {e}", None

# ================== WhatsApp Webhook =========================
@app.route("/whatsapp", methods=["POST"])
def whatsapp_voice():
    resp = MessagingResponse()
    num_media = int(request.form.get("NumMedia", 0))

    if num_media > 0:
        media_url = request.form.get("MediaUrl0")
        original_text, english_text, audio_bytes = process_voice(media_url)

        if original_text is None:
            resp.message(english_text)  # error message
        else:
            # Send text
            resp.message(f"🎙 Original ({original_text})\n🌐 English: {english_text}")

            # Save audio temporarily
            if audio_bytes:
                os.makedirs("temp", exist_ok=True)
                audio_path = "temp/reply.mp3"
                with open(audio_path, "wb") as f:
                    f.write(audio_bytes)

                # Send audio via Twilio
                try:
                    client.messages.create(
                        from_=TWILIO_WHATSAPP_NUMBER,
                        to=request.form.get("From"),
                        media_url=[f"https://your-server.com/{audio_path}"]
                    )
                except Exception as e:
                    resp.message(f"⚠ Audio reply failed: {e}")

    else:
        resp.message("🎙 Please send a *voice note* in any Indian language.")

    return str(resp)

# ================== Run Flask =========================
if __name__ == "__main__":
    print("🚀 WhatsApp Voice Bot running on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)