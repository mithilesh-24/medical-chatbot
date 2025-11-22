import time
import mysql.connector
from twilio.rest import Client
from typing import Any, Sequence, cast

TWILIO_ACCOUNT_SID = ""
TWILIO_AUTH_TOKEN = ""
TWILIO_WHATSAPP_NUMBER = "whatsapp:+14155238886"

RECIPIENTS = [
    "whatsapp:+919677817623",
    "whatsapp:+918825830004",
    "whatsapp:+919487478557",
    "whatsapp:+918825806565"
]

def send_awareness_message():
    try:
        connection = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            database="chatbotvac"
        )
        cursor = connection.cursor(dictionary=True)

        cursor.execute("""
            SELECT d.name, dc.total_cases, d.description, d.prevention
            FROM disease_cases dc
            JOIN diseases d ON dc.disease_id = d.disease_id
            ORDER BY dc.total_cases DESC
            LIMIT 3
        """)
        raw_rows = cursor.fetchall()
        top_diseases: Sequence[dict[str, Any]] = cast(Sequence[dict[str, Any]], raw_rows)

        cursor.close()
        connection.close()

        awareness_message = "📢 Disease Awareness Alert\n\n"
        for d in top_diseases:
            awareness_message += f"🦠 {d['name']} ({d['total_cases']} cases)\n"
            awareness_message += f"Description: {d['description']}\n\n"
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        for to_number in RECIPIENTS:
            try:
                msg = client.messages.create(
                    from_=TWILIO_WHATSAPP_NUMBER,
                    body=awareness_message,
                    to=to_number
                )
                print(f"✅ Message sent to {to_number}: SID {msg.sid}")
            except Exception as e:
                print(f"❌ Failed to send to {to_number}: {e}")

    except mysql.connector.Error as err:
        print("Database error:", err)

while True:
    send_awareness_message()
    print("⏳ Waiting 2 minutes before next send...\n")
    time.sleep(120)