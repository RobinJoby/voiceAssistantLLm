# AI Personal Assistant

A voice + text AI assistant built with Python, Whisper, Ollama/Gemini, Gradio, and TTS.

## Features

- Speech to text with Whisper
- Hybrid LLM support:
  - Local model with Ollama (phi3 or llama3)
  - Cloud model with Gemini API
- Streaming responses (typing effect)
- Conversational memory (recent message context)
- Command routing before LLM call
- Voice output with pyttsx3 (offline) or gTTS
- Chat-style Gradio UI
- Separate send actions for text and voice

## Project Structure

- app.py: Main application
- .env: Local environment variables (not committed)
- .gitignore: Ignore rules for local/dev artifacts

## Requirements

- Python 3.10+
- Ollama (for local mode)
- Microphone access (for voice input)

Python packages used by this project:

- gradio
- openai-whisper
- python-dotenv
- langchain-ollama
- langchain-google-genai
- pyttsx3
- gTTS

## Setup

1. Clone the repo and open the folder.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install gradio openai-whisper python-dotenv langchain-ollama langchain-google-genai pyttsx3 gTTS
```

4. If using local model mode (recommended):

```bash
ollama pull phi3
# or
ollama pull llama3
```

5. If using Gemini cloud mode, create a .env file:

```env
GOOGLE_API_KEY=your_api_key_here
```

## Configuration

Edit the config section in app.py:

- USE_LOCAL = True: Use Ollama local model
- USE_LOCAL = False: Use Gemini API
- USE_SMALLER_MODEL = True: Use phi3 (faster)
- USE_PYTTSX3 = True: Use offline TTS (recommended for speed)
- MEMORY_SIZE = 6: Number of recent messages used in prompt context

## Run

```bash
python app.py
```

Then open:

- http://127.0.0.1:7860

## How to Use

- Type text and click Send Text (or press Enter)
- Record voice and click Send Voice
- Assistant streams response in chat
- Voice output is generated after full text response

## Built-in Commands

You can type or speak these commands:

- What time is it
- Open Google
- Open YouTube
- Open GitHub
- Clear chat

## Troubleshooting

### 1) Gradio format errors (messages format)

If you see message format errors, ensure the app is run from the same virtual environment where Gradio is installed.

### 2) Local model not found

Pull the model first:

```bash
ollama pull phi3
```

### 3) Gemini key error

If you see missing API key errors, add GOOGLE_API_KEY to .env or switch USE_LOCAL=True.

### 4) Slow responses

- Set USE_SMALLER_MODEL=True (phi3)
- Keep USE_PYTTSX3=True for faster offline audio generation
- Reduce MEMORY_SIZE if needed

## Notes

- Audio response files are generated as response_<timestamp>.mp3
- These files are ignored by .gitignore
- For production, consider adding logging, request limits, and persistent conversation storage

## License

This project is for learning and experimentation. Add a license file if you plan to distribute it.

