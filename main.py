import os
import queue
import json
import subprocess
import sounddevice as sd
from vosk import Model, KaldiRecognizer
from google import genai
import os
import time

# =============================
# CONFIG
# =============================
VOSK_MODEL_PATH = "vosk-model-small-en-us-0.15"
SAMPLE_RATE = 16000

# =============================
# Gemini Setup
# =============================
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

SYSTEM_PROMPT = """
You are a professional phone support agent.
Keep responses short, polite, and conversational.
Speak like you are on a real phone call.
"""

# =============================
# Vosk Setup
# =============================
print("Loading Vosk model...")
vosk_model = Model(VOSK_MODEL_PATH)
recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)

audio_queue = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    audio_queue.put(bytes(indata))

# =============================
# Text To Speech (Pico)
# =============================
def speak(text):
    print("Agent:", text)
    subprocess.run(
        f'pico2wave -w response.wav "{text}" && aplay response.wav',
        shell=True
    )

# =============================
# LLM Call
# =============================
def get_llm_response(user_text):
    prompt = SYSTEM_PROMPT + "\nUser: " + user_text + "\nAgent:"
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    
    return response.text.strip()

# =============================
# Main Loop
# =============================
print("Starting Interactive Calling Agent...")
print("Speak into your microphone...\n")

with sd.RawInputStream(
    samplerate=SAMPLE_RATE,
    blocksize=8000,
    dtype="int16",
    channels=1,
    callback=audio_callback
):
    while True:
        data = audio_queue.get()

        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            user_text = result.get("text", "")

            if user_text:
                print("User:", user_text)

                # Get AI response
                reply = get_llm_response(user_text)

                # Small delay to feel like real call
                time.sleep(0.5)

                # Speak response
                speak(reply)