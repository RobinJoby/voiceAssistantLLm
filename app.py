import os
import time
import whisper
from dotenv import load_dotenv

# Load environment variables (for local)
load_dotenv()

# ===============================
# CONFIG
# ===============================
USE_LOCAL = True  # 🔥 Change to True for Ollama, False for Gemini

# ===============================
# SPEECH TO TEXT (Whisper)
# ===============================
model = whisper.load_model("base")

def speech_to_text(audio):
    try:
        if isinstance(audio, tuple):
            audio = audio[0]

        result = model.transcribe(audio)
        print("User said:", result["text"])
        return result["text"]

    except Exception as e:
        return f"Speech error: {str(e)}"


# ===============================
# LLM SETUP (Ollama OR Gemini)
# ===============================
if USE_LOCAL:
    print("Using Ollama (local LLM)")
    from langchain_ollama import OllamaLLM
    llm = OllamaLLM(model="llama3")
else:
    from langchain_google_genai import ChatGoogleGenerativeAI
    print("Using Gemini (Google API)")
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("❌ GOOGLE_API_KEY not found. Check your .env or environment variables.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key
    )


def get_response(text):
    try:
        response = llm.invoke(text)
        return response if USE_LOCAL else response.content
    except Exception as e:
        return f"LLM error: {str(e)}"


# ===============================
# TEXT TO SPEECH
# ===============================
from gtts import gTTS

def speak(text):
    try:
        filename = f"response_{int(time.time())}.mp3"
        tts = gTTS(text)
        tts.save(filename)
        return filename
    except Exception as e:
        return None


# ===============================
# MAIN ASSISTANT FUNCTION
# ===============================
def assistant(audio):
    try:
        text = speech_to_text(audio)

        if "error" in text.lower():
            return text, None

        response = get_response(text)

        if "error" in response.lower():
            return response, None

        audio_out = speak(response)

        return response, audio_out

    except Exception as e:
        return f"Error: {str(e)}", None


# ===============================
# UI (Gradio)
# ===============================
import gradio as gr

with gr.Blocks() as app:
    gr.Markdown("# 🎤 AI Voice Assistant")
    gr.Markdown("Speak → AI responds with voice")

    audio_input = gr.Audio(type="filepath", label="🎙 Speak here")
    text_output = gr.Textbox(label="🤖 AI Response")
    audio_output = gr.Audio(label="🔊 Voice Response")

    audio_input.change(
        fn=assistant,
        inputs=audio_input,
        outputs=[text_output, audio_output]
    )

app.launch(theme=gr.themes.Soft())