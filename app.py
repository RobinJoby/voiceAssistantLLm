import os
import time
import json
import webbrowser
from datetime import datetime
from dotenv import load_dotenv
import whisper
import gradio as gr

# Load environment variables
load_dotenv()

# ===============================
# CONFIG
# ===============================
USE_LOCAL = True  # 🔥 Change to True for Ollama, False for Gemini
MEMORY_SIZE = 6  # Number of messages to keep in context
USE_PYTTSX3 = True  # Set to True for faster offline TTS, False for gTTS
USE_SMALLER_MODEL = True  # Use phi3 (smaller) instead of llama3

# ===============================
# SPEECH TO TEXT (Whisper)
# ===============================
print("🔄 Loading Whisper model...")
model = whisper.load_model("base")

def speech_to_text(audio_file):
    """Convert speech to text using Whisper."""
    try:
        if not audio_file:
            return None
        
        if isinstance(audio_file, tuple):
            audio_file = audio_file[0]

        result = model.transcribe(audio_file)
        text = result["text"].strip()
        print(f"🎤 User said: {text}")
        return text

    except Exception as e:
        return f"❌ Speech error: {str(e)}"


# ===============================
# LLM SETUP (Ollama OR Gemini)
# ===============================
if USE_LOCAL:
    print("🔥 Using Ollama (local LLM)")
    from langchain_ollama import OllamaLLM
    
    MODEL_NAME = "phi3" if USE_SMALLER_MODEL else "llama3"
    llm = OllamaLLM(model=MODEL_NAME)
    print(f"✅ Ollama loaded: {MODEL_NAME}")
else:
    print("☁️ Using Gemini (Google API)")
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("❌ GOOGLE_API_KEY not found. Check your .env file.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key
    )
    print("✅ Gemini loaded")


# ===============================
# CONVERSATIONAL MEMORY
# ===============================
conversation_memory = []

def add_to_memory(role, content):
    """Add message to conversation memory."""
    conversation_memory.append({
        "role": role,
        "content": content
    })
    # Keep only last N messages
    if len(conversation_memory) > MEMORY_SIZE * 2:
        conversation_memory.pop(0)

def build_prompt_with_memory(user_text):
    """Build prompt including conversation history."""
    context = "\n".join([
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in conversation_memory[-MEMORY_SIZE:]
    ])
    
    system_prompt = (
        "You are ChatGPT-style assistant focused on the user's latest request only. "
        "Ignore any pasted background context, prior examples, or quoted conversations unless they are needed to understand the final request. "
        "Answer briefly, clearly, and directly. "
        "If the request is ambiguous, ask one short clarifying question instead of producing a long response. "
        "Do not restate the entire prompt or the pasted context."
    )
    
    if context:
        full_prompt = (
            f"{system_prompt}\n\n"
            f"Recent conversation:\n{context}\n\n"
            f"Latest user request:\n<user_message>\n{user_text}\n</user_message>\n\n"
            f"Answer:"
        )
    else:
        full_prompt = (
            f"{system_prompt}\n\n"
            f"Latest user request:\n<user_message>\n{user_text}\n</user_message>\n\n"
            f"Answer:"
        )
    
    return full_prompt

def clear_memory():
    """Clear conversation memory."""
    global conversation_memory
    conversation_memory = []
    return "✅ Chat history cleared"


# ===============================
# TEXT TO SPEECH
# ===============================
if USE_PYTTSX3:
    import pyttsx3
    tts_engine = pyttsx3.init()
    tts_engine.setProperty('rate', 150)
    
    def speak(text):
        """Text-to-speech using pyttsx3 (faster, offline)."""
        try:
            filename = f"response_{int(time.time())}.mp3"
            tts_engine.save_to_file(text, filename)
            tts_engine.runAndWait()
            return filename
        except Exception as e:
            print(f"❌ TTS error: {str(e)}")
            return None
else:
    from gtts import gTTS
    
    def speak(text):
        """Text-to-speech using gTTS."""
        try:
            filename = f"response_{int(time.time())}.mp3"
            tts = gTTS(text, lang='en', slow=False)
            tts.save(filename)
            return filename
        except Exception as e:
            print(f"❌ TTS error: {str(e)}")
            return None


# ===============================
# COMMAND EXECUTION
# ===============================
def handle_command(text):
    """Detect and execute commands. Returns (executed, response)."""
    text_lower = text.lower().strip()
    
    # Clear chat command
    if any(phrase in text_lower for phrase in ["clear chat", "clear history", "reset"]):
        return True, clear_memory()
    
    # Time command
    if any(phrase in text_lower for phrase in ["what time", "current time", "tell me time"]):
        current_time = datetime.now().strftime("%I:%M %p")
        response = f"The current time is {current_time}"
        return True, response
    
    # Open website commands
    if "open" in text_lower:
        if "google" in text_lower:
            webbrowser.open("https://www.google.com")
            return True, "Opening Google..."
        elif "youtube" in text_lower:
            webbrowser.open("https://www.youtube.com")
            return True, "Opening YouTube..."
        elif "github" in text_lower:
            webbrowser.open("https://www.github.com")
            return True, "Opening GitHub..."
    
    return False, None


# ===============================
# STREAMING RESPONSE GENERATOR
# ===============================
def get_response_streaming(user_text):
    """
    Stream responses progressively (ChatGPT-style typing effect).
    - For Ollama: yields chunks as they stream
    - For Gemini: yields word-by-word for typing effect
    """
    try:
        full_prompt = build_prompt_with_memory(user_text)
        
        if USE_LOCAL:
            # Ollama streaming - accumulate and yield chunks
            full_response = ""
            for chunk in llm.stream(full_prompt):
                full_response += chunk
                yield full_response
        else:
            # Gemini - get full response, then yield word-by-word for typing effect
            response = llm.invoke(full_prompt)
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            words = response_text.split()
            accumulated = ""
            for word in words:
                accumulated += word + " "
                yield accumulated.strip()
    
    except Exception as e:
        yield f"❌ LLM error: {str(e)}"


# ===============================
# MAIN ASSISTANT FUNCTION (STREAMING + MEMORY + COMMANDS)
# ===============================
def assistant(audio_input, text_input, chat_history):
    """
    Main assistant function with:
    - Dual input (audio or text)
    - Command detection
    - Streaming responses
    - Conversation memory
    - Audio generation
    
    Yields: (chat_history, audio_file) progressively
    """
    try:
        chat_history = chat_history or []

        # Get user message from audio or text
        if text_input and text_input.strip():
            user_message = text_input.strip()
        elif audio_input is not None:
            user_message = speech_to_text(audio_input)
        else:
            empty_msg = "⚠️ Please provide audio or text input"
            if chat_history:
                chat_history[-1]["content"] = empty_msg
            else:
                chat_history = [{"role": "assistant", "content": empty_msg}]
            yield chat_history, None
            return
        
        if not user_message or "error" in user_message.lower():
            if chat_history:
                chat_history[-1]["content"] = user_message or "❌ No input received"
            else:
                chat_history = [{"role": "assistant", "content": user_message or "❌ No input received"}]
            yield chat_history, None
            return
        
        # Add user message to chat history and memory
        chat_history.append({"role": "user", "content": user_message})
        chat_history.append({"role": "assistant", "content": ""})
        add_to_memory("user", user_message)
        
        # Check for commands
        is_command, command_response = handle_command(user_message)
        
        if is_command:
            chat_history[-1]["content"] = command_response
            add_to_memory("assistant", command_response)
            yield chat_history, None
            return
        
        # Stream LLM response
        full_response = ""
        for partial_response in get_response_streaming(user_message):
            full_response = partial_response
            chat_history[-1]["content"] = partial_response
            yield chat_history, None
        
        # Check for errors
        if "error" in full_response.lower():
            add_to_memory("assistant", full_response)
            yield chat_history, None
            return
        
        # Generate audio AFTER full response is ready
        audio_file = speak(full_response)
        
        # Add final response to memory
        add_to_memory("assistant", full_response)
        
        # Yield final result with audio
        yield chat_history, audio_file

    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        if chat_history and isinstance(chat_history[-1], dict):
            chat_history[-1]["content"] = error_msg
        else:
            chat_history.append({"role": "assistant", "content": error_msg})
        yield chat_history, None


def send_text_message(text_input, chat_history):
    """Send a typed message without considering microphone input."""
    yield from assistant(None, text_input, chat_history)


def send_voice_message(audio_input, chat_history):
    """Send a recorded voice message without considering typed input."""
    yield from assistant(audio_input, None, chat_history)


# ===============================
# GRADIO UI (PROFESSIONAL CHAT INTERFACE)
# ===============================
CHATGPT_CSS = """
.gradio-container {
    background: #0f1117 !important;
    color: #e5e7eb !important;
}

#main-wrapper {
    max-width: 980px;
    margin: 0 auto;
    padding: 16px 12px 28px;
}

#chatbot {
    min-height: 600px;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    background: #111827;
}

#composer, #voice-panel, #status-bar {
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    background: rgba(17, 24, 39, 0.92);
    padding: 14px;
}

#text_input textarea {
    border-radius: 14px !important;
    background: #0b1220 !important;
    color: #e5e7eb !important;
}

#text_input textarea::placeholder {
    color: #94a3b8 !important;
}

#send_button, #clear_button {
    border-radius: 999px !important;
}

#send_button {
    background: linear-gradient(135deg, #10b981, #22c55e) !important;
    color: white !important;
}
"""

with gr.Blocks(title="🎤 AI Voice Assistant", css=CHATGPT_CSS) as app:
    gr.Markdown("# 🎤 AI Voice Assistant")
    gr.Markdown("**Voice + Text interaction with streaming responses and chat memory**")
    
    with gr.Column(elem_id="main-wrapper"):
        gr.Markdown("### 💬 Chat")
        chatbot = gr.Chatbot(
            label="Conversation",
            height=560,
            show_label=False,
            layout="bubble",
            avatar_images=(None, None),
            elem_id="chatbot"
        )

        with gr.Column(elem_id="composer"):
            gr.Markdown("### ✍️ Message")
            text_input = gr.Textbox(
                label="",
                placeholder="Type a message and press Send or Enter...",
                lines=2,
                interactive=True,
                show_label=False,
                elem_id="text_input"
            )

            with gr.Row():
                text_send_btn = gr.Button("Send Text", variant="primary", scale=2, elem_id="send_button")
                voice_send_btn = gr.Button("Send Voice", scale=2, elem_id="send_button")
                clear_btn = gr.Button("Clear", scale=1, elem_id="clear_button")

        with gr.Column(elem_id="voice-panel"):
            gr.Markdown("### 🎙️ Voice")
            audio_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="",
                interactive=True,
                show_label=False
            )

            audio_output = gr.Audio(
                label="",
                interactive=False,
                show_label=False
            )

        with gr.Column(elem_id="status-bar"):
            status = gr.Textbox(
                label="Status",
                value="Ready",
                interactive=False,
                show_label=False
            )

            gr.Markdown(
                "**Commands:** `What time is it?`, `Open Google`, `Clear chat`\n\n"
                f"**Model:** {('Ollama (Local)' if USE_LOCAL else 'Gemini (Cloud)')}"
            )
    
    # Button actions
    def update_status(msg):
        return msg
    
    text_send_btn.click(
        fn=lambda: update_status("🔄 Processing..."),
        outputs=status
    ).then(
        fn=send_text_message,
        inputs=[text_input, chatbot],
        outputs=[chatbot, audio_output]
    ).then(
        fn=lambda: ("", "Ready"),
        outputs=[text_input, status]
    ).then(
        fn=lambda: update_status("✅ Done"),
        outputs=status
    )

    voice_send_btn.click(
        fn=lambda: update_status("🔄 Processing..."),
        outputs=status
    ).then(
        fn=send_voice_message,
        inputs=[audio_input, chatbot],
        outputs=[chatbot, audio_output]
    ).then(
        fn=lambda: (gr.update(value=None), "Ready"),
        outputs=[audio_input, status]
    ).then(
        fn=lambda: update_status("✅ Done"),
        outputs=status
    )

    text_input.submit(
        fn=lambda: update_status("🔄 Processing..."),
        outputs=status
    ).then(
        fn=send_text_message,
        inputs=[text_input, chatbot],
        outputs=[chatbot, audio_output]
    ).then(
        fn=lambda: ("", "Ready"),
        outputs=[text_input, status]
    ).then(
        fn=lambda: update_status("✅ Done"),
        outputs=status
    )
    
    def clear_all():
        clear_memory()
        return [], "✅ Cleared", "", None, None
    
    clear_btn.click(
        fn=clear_all,
        outputs=[chatbot, status, text_input, audio_input, audio_output]
    )

# Launch
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 AI Voice Assistant Starting...")
    print("="*50)
    app.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft()
    )