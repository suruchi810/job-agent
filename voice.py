"""Turns a short voice recording into text with Whisper on Groq, for the mic button in the mobile app."""
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "whisper-large-v3"  # the "turbo" model is faster, but it understood Hinglish worse in my tests

# Language "en" plus an example in Hinglish: then Hindi words come in English letters, and the agent answers in Hinglish.
LANGUAGE = "en"
EXAMPLE = "Mujhe Bhilai mein developer ki naukri chahiye, mera resume dekho aur batao kaunsi job sahi hai."

# Whisper often invents these when nobody speaks. It can invent more, so the app does not send silent recordings.
SILENCE = {"", "you", "thank you", "terima kasih"}


def transcribe(data, file_name, api_key, client=None):
    """Returns the spoken text, or "" if nothing was said. Whisper knows the audio format from the file name."""
    client = client or OpenAI(base_url=GROQ_BASE_URL, api_key=api_key, timeout=30, max_retries=1)
    reply = client.audio.transcriptions.create(
        model=MODEL, file=(file_name, data), language=LANGUAGE, prompt=EXAMPLE, temperature=0
    )
    text = reply.text.strip()
    return "" if text.lower().strip(" .?!") in SILENCE else text
