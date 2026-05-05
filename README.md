# SARVABODH.AI

<p align="center">
  <img src="brand_logo.png" alt="SARVABODH.AI logo" width="140" />
</p>

<p align="center">
  <strong>A professional AI workspace for chat, document analysis, website review, media workflows, translation, and SQL generation.</strong>
</p>

<p align="center">
  Built by <strong>Shashwat Mishra</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-black?style=for-the-badge" alt="Ollama" />
  <img src="https://img.shields.io/badge/OpenRouter-Cloud%20Fallback-blue?style=for-the-badge" alt="OpenRouter" />
  <img src="https://img.shields.io/badge/Groq-Optional%20Fallback-orange?style=for-the-badge" alt="Groq" />
  <img src="https://img.shields.io/badge/Python-3.12+-green?style=for-the-badge" alt="Python" />
</p>

---

## Overview

SARVABODH.AI is a Streamlit-based AI application designed to bring multiple practical workflows into one clean interface:

- direct AI chat
- document question answering
- website content extraction and review
- video audio extraction for follow-up analysis
- translation
- text-to-SQL generation
- AI voice playback for responses

The app is built to prefer local inference through Ollama when available, then gracefully fall back to cloud providers when configured.

---

## What The App Does

### 1. Chat With AI Bot

- Text-first conversation interface
- Timestamped conversation history
- Optional `AI Voice` playback toggle
- Responses are currently forced to English for consistency

### 2. Chat With Documents

Supports:

- PDF
- DOCX
- PPTX
- XLSX

Workflow:

- upload one or more files
- extract text
- ask contextual questions against the extracted content
- review a persistent chat history for the session

### 3. Chat With Websites

Workflow:

- enter a URL
- fetch visible website text
- review extracted content
- ask follow-up questions grounded in the fetched page text

### 4. Chat With Media

Current media workflow:

- upload a video file (`mp4`, `avi`, `mov`)
- extract audio from the video
- review extracted audio inside the UI

Current limitation:

- follow-up video questions are not fully transcribed and answered yet
- the UI warns that transcription for video questions is not implemented

### 5. AI Translator

Supports:

- raw text translation
- PDF text extraction before translation

Current target language options in the UI:

- `en`
- `hi`
- `es`
- `fr`
- `de`
- `bn`
- `ta`
- `te`

### 6. Text To SQL

Workflow:

- enter a natural language query
- convert the query into SQL
- display the generated statement in a formatted code block

---

## Feature Summary

| Area | Capability | Status |
|---|---|---|
| Chat | General AI conversation | Available |
| Chat | AI voice playback | Available |
| Chat | Voice input | Removed |
| Documents | PDF/DOCX/PPTX/XLSX extraction | Available |
| Documents | Contextual Q&A | Available |
| Websites | URL text extraction | Available |
| Websites | Contextual Q&A | Available |
| Media | Video upload | Available |
| Media | Audio extraction from video | Available |
| Media | Audio-based Q&A from video | Partial |
| Translation | Text translation | Available |
| Translation | PDF translation | Available |
| SQL | Natural language to SQL | Available |
| Backend | Local Ollama preference | Available |
| Backend | OpenRouter fallback | Available when configured |
| Backend | Groq fallback | Available when configured |
| Voice | Gemini TTS fallback chain | Available when configured |
| Voice | ElevenLabs TTS fallback chain | Available when configured |

---

## User Workflow

```mermaid
flowchart TD
    A[User opens SARVABODH.AI] --> B{Choose task}
    B --> C[Chat With AI Bot]
    B --> D[Chat With Documents]
    B --> E[Chat With Websites]
    B --> F[Chat With Media]
    B --> G[AI Translator]
    B --> H[Text To SQL]

    C --> C1[Type message]
    C1 --> C2[LLM response]
    C2 --> C3[Optional AI Voice playback]

    D --> D1[Upload PDF DOCX PPTX XLSX]
    D1 --> D2[Extract text]
    D2 --> D3[Ask document questions]
    D3 --> D4[Receive contextual answers]

    E --> E1[Enter URL]
    E1 --> E2[Fetch visible page text]
    E2 --> E3[Ask follow-up questions]
    E3 --> E4[Receive contextual answers]

    F --> F1[Upload video]
    F1 --> F2[Extract audio]
    F2 --> F3[Review extracted audio]
    F3 --> F4[Video follow-up UI]

    G --> G1[Enter text or upload PDF]
    G1 --> G2[Select target language]
    G2 --> G3[Translate]

    H --> H1[Enter natural language query]
    H1 --> H2[Generate SQL]
```

---

## System Block Diagram

```mermaid
flowchart LR
    UI[Streamlit UI] --> CHAT[Chat Controller]
    UI --> DOC[Document Processing]
    UI --> WEB[Website Extraction]
    UI --> MEDIA[Media Processing]
    UI --> TRANS[Translation]
    UI --> SQL[Text to SQL]
    UI --> VOICE[AI Voice Playback]

    DOC --> PDF[PyPDF2]
    DOC --> WORD[python-docx]
    DOC --> PPT[pptx]
    DOC --> XLS[pandas]

    WEB --> BS[BeautifulSoup]
    WEB --> REQ[requests]

    MEDIA --> MOVIEPY[MoviePy]
    MEDIA --> AUDIO[Speech / Audio helpers]

    TRANS --> DT[deep-translator]
    SQL --> LLM
    CHAT --> LLM

    LLM --> OLLAMA[Ollama Local Models]
    LLM --> OPENROUTER[OpenRouter Fallback]
    LLM --> GROQ[Groq Fallback]

    VOICE --> GEMINI[Gemini TTS]
    VOICE --> ELEVEN[ElevenLabs TTS]
    VOICE --> GTTS[gTTS]
    VOICE --> BROWSER[Browser SpeechSynthesis]
```

---

## Response Pipeline

### Text Response Order

1. Ollama local model
2. OpenRouter fallback
3. Groq fallback
4. User-facing temporary unavailability message if all providers fail

### Voice Response Order

1. Gemini TTS
2. ElevenLabs TTS
3. gTTS
4. Browser voice fallback

Notes:

- Hinglish voice handling has custom normalization for better pronunciation
- `SARVABODH.AI` is normalized for better spoken pronunciation

---

## Current Architecture Notes

- The app is a single-file Streamlit application centered around `app.py`
- Session state is used for chat histories, UI state, and voice state
- Provider configuration is loaded from environment variables or Streamlit secrets
- Voice playback is browser-assisted through injected client-side audio logic

---

## Repository Structure

```text
SARVABODH.AI/
├── app.py
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── apt.txt
├── .streamlit/
├── brand_logo.png
├── right_panel_bg.jpeg
└── LICENSE
```

---

## Installation

### Local Python Setup

#### Prerequisites

- Python 3.12 or newer recommended
- pip
- FFmpeg available on the machine for media processing
- Optional: Ollama installed locally

#### Install

```bash
pip install -r requirements.txt
```

#### Run

```bash
streamlit run app.py
```

App URL:

```text
http://localhost:8501
```

---

## Docker Setup

### Build

```bash
docker build -t shashwatmishra062/sarvabodh-ai:latest .
```

### Run

```bash
docker run -d ^
  --name SARVABODH.AI ^
  -p 8501:8501 ^
  --env-file .env ^
  -e OLLAMA_HOST=http://host.docker.internal:11434 ^
  shashwatmishra062/sarvabodh-ai:latest
```

### Stop

```bash
docker stop SARVABODH.AI
docker rm SARVABODH.AI
```

### Docker Compose

```bash
set IMAGE_NAME=shashwatmishra062/sarvabodh-ai:latest
docker compose pull
docker compose up --build
```

### Docker Hub

```bash
docker login
docker build -t shashwatmishra062/sarvabodh-ai:latest .
docker push shashwatmishra062/sarvabodh-ai:latest
```

### Pull From Docker Hub

```bash
docker pull shashwatmishra062/sarvabodh-ai:latest
```

Container name is set to `SARVABODH.AI`, while the Docker Hub image name stays lowercase for registry compatibility.

---

## Environment Variables

The app reads configuration from:

- `.env`
- Streamlit secrets
- runtime environment variables

### Core LLM Settings

| Variable | Purpose | Example |
|---|---|---|
| `OLLAMA_HOST` | Local Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Preferred local model | `gemma3:4b` |
| `OPENROUTER_API_KEY` | OpenRouter fallback access | `...` |
| `OPENROUTER_MODELS` | Comma-separated OpenRouter models | `meta-llama/...` |
| `GROQ_API_KEY` | Groq fallback access | `...` |
| `GROQ_MODELS` | Comma-separated Groq models | `llama-3.1-8b-instant,...` |
| `MAX_CLOUD_CONTEXT_CHARS` | Context truncation size | `12000` |

### Voice Settings

| Variable | Purpose | Example |
|---|---|---|
| `GEMINI_API_KEY` | Gemini TTS access | `...` |
| `GEMINI_TTS_MODEL` | Gemini voice model | `gemini-3.1-flash-tts-preview` |
| `GEMINI_TTS_VOICE` | Gemini prebuilt voice | `Charon` |
| `ELEVENLABS_API_KEY` | ElevenLabs API key | `...` |
| `ELEVEN_LAB_API_KEY` | Supported alias for ElevenLabs key | `...` |
| `ELEVENLABS_BASE_URL` | ElevenLabs API base URL | `https://api.elevenlabs.io` |
| `ELEVENLABS_TTS_MODEL` | ElevenLabs model | `eleven_multilingual_v2` |
| `ELEVENLABS_VOICE_ID` | Optional pinned voice | `...` |
| `ELEVENLABS_OUTPUT_FORMAT` | Audio output format | `mp3_44100_128` |

---

## Streamlit Cloud Setup

Put secrets in Streamlit Cloud under:

`App Settings -> Secrets`

Example:

```toml
OLLAMA_HOST = "http://host.docker.internal:11434"
OLLAMA_MODEL = "gemma3:4b"

OPENROUTER_API_KEY = "your_openrouter_key"
OPENROUTER_MODELS = "meta-llama/llama-3.1-8b-instruct:free,mistralai/mistral-7b-instruct:free,google/gemma-2-9b-it:free"

GROQ_API_KEY = "your_groq_key"
GROQ_MODELS = "llama-3.1-8b-instant,llama3-8b-8192"

GEMINI_API_KEY = "your_gemini_key"
GEMINI_TTS_MODEL = "gemini-3.1-flash-tts-preview"
GEMINI_TTS_VOICE = "Charon"

ELEVENLABS_API_KEY = "your_elevenlabs_key"
ELEVENLABS_TTS_MODEL = "eleven_multilingual_v2"
ELEVENLABS_OUTPUT_FORMAT = "mp3_44100_128"
```

---

## End-to-End Workflow Details

### Chat With AI Bot

1. User enters a text prompt
2. App builds the response style prompt
3. App sends the request to the text backend
4. Local Ollama is attempted first
5. If local response is unavailable, cloud fallback is attempted
6. Answer is streamed into the chat UI
7. If `AI Voice` is enabled, the spoken output pipeline is triggered

### Chat With Documents

1. User uploads one or more files
2. File type-specific extraction functions read the contents
3. Extracted text is merged into one working context
4. User asks a question
5. The app sends both the question and extracted content into the chat pipeline
6. A contextual answer is returned and saved to history

### Chat With Websites

1. User enters a URL
2. App fetches the webpage
3. BeautifulSoup extracts readable content
4. User asks a contextual question
5. Response is generated against the captured website text

### Chat With Media

1. User uploads a video
2. MoviePy extracts audio
3. Audio preview is rendered
4. Follow-up question field is shown
5. Current implementation warns that full transcription-backed video Q&A is not yet implemented

### AI Translator

1. User enters text or uploads a PDF
2. PDF text is extracted if needed
3. Target language is selected
4. `deep-translator` performs the translation
5. Translated result is displayed

### Text To SQL

1. User enters a natural language query
2. Prompt is sent to the LLM conversion path
3. SQL-only output is cleaned
4. SQL is rendered in a code block

---

## Technologies Used

### Frontend

- Streamlit

### LLM and Inference

- Ollama
- OpenRouter
- Groq

### Voice and Audio

- Gemini TTS
- ElevenLabs
- gTTS
- Browser SpeechSynthesis
- MoviePy

### File and Content Processing

- PyPDF2
- python-docx
- python-pptx
- pandas
- BeautifulSoup
- requests
- deep-translator

---

## Supported Inputs

### Files

- PDF
- DOCX
- PPTX
- XLSX
- MP4
- AVI
- MOV

### URL Input

- public website URLs reachable from the runtime environment

### Text Input

- chat prompts
- translation requests
- SQL generation prompts

---

## Known Limitations

- Video follow-up Q&A is not fully implemented after audio extraction
- The app is primarily centered around one large `app.py` file rather than modular packages
- Voice quality depends on which providers and local browser voices are configured
- Cloud fallback providers require valid API keys
- The application currently forces text answers to English

---

## Recommended Improvements

- split `app.py` into feature modules
- add automated tests for extraction and provider fallback paths
- persist conversations beyond the Streamlit session
- implement full audio transcription-backed media Q&A
- add status indicators for active text provider and active voice provider
- add richer error reporting for provider failures

---

## Demo

### Working Video

<p align="center">
  <a href="https://youtu.be/A2i7E-u_wKs">
    <img src="https://img.youtube.com/vi/A2i7E-u_wKs/0.jpg" alt="SARVABODH.AI demo video" width="900" />
  </a>
</p>

---

## License

This project is licensed under the Apache-2.0 License. See [LICENSE](LICENSE) for details.

---

## Credits

Created and developed by **Shashwat Mishra**.

If you use or extend this project, please preserve appropriate credit.
