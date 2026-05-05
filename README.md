# SARVABODH.AI

<p align="center">
  <img src="brand_logo.png" alt="SARVABODH.AI logo" width="160" />
</p>

<p align="center">
  <strong>A premium AI workspace for conversation, document intelligence, website understanding, media analysis, translation, SQL generation, and voice-first interaction.</strong>
</p>

<p align="center">
  Designed and developed by <strong>Shashwat Mishra</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Frontend-Streamlit-EA4335?style=for-the-badge" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Inference-Ollama-111111?style=for-the-badge" alt="Ollama" />
  <img src="https://img.shields.io/badge/Vector%20Store-Qdrant-FF4F8B?style=for-the-badge" alt="Qdrant" />
  <img src="https://img.shields.io/badge/Fallback-OpenRouter%20%7C%20Groq-2563EB?style=for-the-badge" alt="Cloud fallback" />
  <img src="https://img.shields.io/badge/Audio-Faster%20Whisper%20%7C%20TTS-059669?style=for-the-badge" alt="Audio stack" />
  <img src="https://img.shields.io/badge/Python-3.12+-F59E0B?style=for-the-badge" alt="Python" />
</p>

<p align="center">
  <a href="https://youtu.be/A2i7E-u_wKs">Demo Video</a>
</p>

---

## Executive Summary

SARVABODH.AI is a unified AI operations workspace built to bring practical, high-value workflows into one polished interface. It combines local-first inference, source-grounded answers, document and website understanding, video-based analysis, multilingual translation, text-to-SQL generation, and voice playback into a single Streamlit application.

The product is designed around one simple principle:

**make advanced AI workflows feel immediate, useful, and production-oriented for real users.**

---

## Why SARVABODH.AI Exists

Most AI applications solve one narrow use case at a time. SARVABODH.AI was built to deliver an integrated workspace where a user can:

- chat with an assistant
- question uploaded documents
- inspect websites
- analyze media files
- translate text and files
- generate SQL from natural language
- listen to spoken responses in real time

Instead of switching across fragmented tools, the user stays inside one environment with one consistent experience.

---

## Experience Highlights

- Local-first architecture with Ollama as the preferred inference layer
- Cloud fallback support through OpenRouter and Groq
- Source-grounded contextual answers using Qdrant retrieval
- Support for document, website, media, translation, SQL, and research workflows
- Real-time AI voice playback with layered TTS fallback logic
- Silent-video support through analyzed key frames
- File translation support across `PDF`, `DOCX`, `PPTX`, `XLSX`, and `TXT`
- Best-effort layout-preserving PDF translation flow using PyMuPDF

---

## Core Modules

### 1. Conversational AI

- Clean chat interface with timestamped history
- Local model preference through Ollama
- Cloud failover when local inference is unavailable
- Streaming answers with live voice playback support

### 2. Document Intelligence

Supported formats:

- `PDF`
- `DOCX`
- `PPTX`
- `XLSX`

Capabilities:

- text extraction
- chunking and embedding
- indexed retrieval through Qdrant
- question answering grounded in uploaded content

### 3. Website Intelligence

Capabilities:

- URL normalization and fetch retries
- page text extraction
- title, metadata, headings, lists, and table extraction
- YouTube URL handling with transcript-aware enrichment where available
- contextual follow-up Q&A

### 4. Media Intelligence

Supported formats:

- `MP4`
- `AVI`
- `MOV`

Capabilities:

- audio extraction
- speech transcription when audio exists
- silent-video fallback through sampled key-frame analysis
- frame thumbnails in the UI
- frame-based question answering

### 5. AI Translator

Capabilities:

- plain-text translation
- file translation
- chunked translation for long inputs
- same-format output for supported files
- stronger structure preservation for `DOCX`, `PPTX`, and `XLSX`
- layout-preserving PDF replacement strategy with best-effort fidelity

Supported output workflows:

- `PDF -> PDF`
- `DOCX -> DOCX`
- `PPTX -> PPTX`
- `XLSX -> XLSX`
- `TXT -> TXT`

### 6. Text to SQL

Capabilities:

- natural-language query conversion
- SQL-only response cleanup
- local-first generation with cloud fallback

### 7. Research Workflow

Capabilities:

- indexed-source selection
- retrieval-backed reasoning
- LangGraph-driven orchestration
- optional CrewAI-based research support

---

## Feature Matrix

| Domain | Capability | Status |
|---|---|---|
| Chat | General AI conversation | Available |
| Chat | Streaming answers | Available |
| Chat | Voice playback | Available |
| Documents | Source extraction | Available |
| Documents | Indexed retrieval Q&A | Available |
| Websites | Web content extraction | Available |
| Websites | Website Q&A | Available |
| Websites | YouTube transcript-aware enrichment | Available |
| Media | Audio extraction | Available |
| Media | Audio transcription | Available |
| Media | Silent-video frame analysis | Available |
| Media | Frame-based question answering | Available |
| Translation | Long-text translation | Available |
| Translation | Same-format file output | Available |
| Translation | Best-effort PDF layout preservation | Available |
| SQL | Natural language to SQL | Available |
| Research | Qdrant-backed retrieval research | Available |
| Voice | Multi-provider TTS fallback | Available |

---

## Product Flow

```mermaid
flowchart TD
    A[User opens SARVABODH.AI] --> B{Choose workflow}
    B --> C[Chat]
    B --> D[Documents]
    B --> E[Websites]
    B --> F[Media]
    B --> G[Translate]
    B --> H[SQL]
    B --> I[Research]

    C --> C1[Type prompt]
    C1 --> C2[Generate streamed answer]
    C2 --> C3[Optional voice playback]

    D --> D1[Upload files]
    D1 --> D2[Extract and index text]
    D2 --> D3[Ask source-grounded questions]

    E --> E1[Enter URL]
    E1 --> E2[Fetch and structure page]
    E2 --> E3[Ask contextual questions]

    F --> F1[Upload video]
    F1 --> F2[Extract audio if present]
    F2 --> F3[Transcribe audio or analyze frames]
    F3 --> F4[Ask video questions]

    G --> G1[Enter text or upload file]
    G1 --> G2[Choose target language]
    G2 --> G3[Return translated output]

    H --> H1[Enter natural language request]
    H1 --> H2[Generate SQL]

    I --> I1[Select indexed sources]
    I1 --> I2[Retrieve evidence]
    I2 --> I3[Generate research answer]
```

---

## System Architecture

```mermaid
flowchart LR
    USER[User] --> UI[Streamlit Interface]

    UI --> CHAT[Chat Engine]
    UI --> DOCS[Document Pipeline]
    UI --> WEB[Website Pipeline]
    UI --> MEDIA[Media Pipeline]
    UI --> TRANS[Translation Pipeline]
    UI --> SQL[SQL Generator]
    UI --> RESEARCH[Research Agent]
    UI --> VOICE[Voice Layer]

    CHAT --> LLM[LLM Routing Layer]
    DOCS --> EXTRACT[Extraction Layer]
    WEB --> FETCH[Fetch and Parse Layer]
    MEDIA --> AUDIO[Audio + Frame Analysis]
    TRANS --> TRANSLATE[Translation Engine]
    SQL --> LLM
    RESEARCH --> RETRIEVE[Retrieval Layer]

    EXTRACT --> QDRANT[Qdrant Vector Store]
    FETCH --> QDRANT
    AUDIO --> QDRANT
    RETRIEVE --> QDRANT

    LLM --> OLLAMA[Ollama Local Models]
    LLM --> OPENROUTER[OpenRouter]
    LLM --> GROQ[Groq]

    VOICE --> GEMINI[Gemini TTS]
    VOICE --> ELEVEN[ElevenLabs]
    VOICE --> GTTS[gTTS]
    VOICE --> BROWSER[Browser SpeechSynthesis]
```

---

## Block Diagram

```mermaid
flowchart TB
    subgraph Presentation
        UI1[Chat UI]
        UI2[Document UI]
        UI3[Website UI]
        UI4[Media UI]
        UI5[Translator UI]
        UI6[SQL UI]
        UI7[Research UI]
    end

    subgraph Application
        APP[Streamlit App Controller]
        STATE[Session State]
        ROUTER[Task Routing]
    end

    subgraph Intelligence
        LLM1[Ollama]
        LLM2[OpenRouter]
        LLM3[Groq]
        RET[Qdrant Retrieval]
        LG[LangGraph]
        CA[CrewAI]
    end

    subgraph Processing
        DOCXPROC[Document Extractors]
        WEBPROC[Web Extraction]
        MEDPROC[Audio and Frame Analysis]
        TRPROC[Translation Engine]
        SQLPROC[SQL Prompting]
        TTS[TTS and Speech Output]
    end

    UI1 --> APP
    UI2 --> APP
    UI3 --> APP
    UI4 --> APP
    UI5 --> APP
    UI6 --> APP
    UI7 --> APP

    APP --> STATE
    APP --> ROUTER

    ROUTER --> DOCXPROC
    ROUTER --> WEBPROC
    ROUTER --> MEDPROC
    ROUTER --> TRPROC
    ROUTER --> SQLPROC
    ROUTER --> TTS
    ROUTER --> RET
    ROUTER --> LLM1
    ROUTER --> LLM2
    ROUTER --> LLM3
    ROUTER --> LG
    ROUTER --> CA
```

---

## Request Lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit UI
    participant A as App Logic
    participant R as Retrieval Layer
    participant M as Model Router
    participant V as Voice Layer

    U->>S: Submit prompt or file
    S->>A: Trigger workflow
    A->>R: Retrieve relevant indexed context
    R-->>A: Return grounded excerpts
    A->>M: Build final model request
    M-->>A: Stream answer
    A-->>S: Render streamed response
    A->>V: Prepare optional speech
    V-->>S: Play audio in browser
```

---

## Architecture Notes

- The application is centered around a Streamlit runtime with a single primary controller file: `app.py`
- Session state handles chat history, workflow state, voice state, and active media context
- Indexed content is stored in Qdrant to support retrieval-backed answers
- Ollama is preferred for local inference to keep the workspace local-first
- Cloud providers are used as fallback layers rather than the default path
- Media analysis supports both audio-based and frame-based understanding
- Translation uses layered providers and file-type-specific preservation strategies

---

## Technology Stack

### Interface and Application Runtime

- Streamlit
- Python 3.12+

### LLM and Reasoning Layer

- Ollama
- OpenRouter
- Groq
- LangGraph
- CrewAI

### Retrieval and Source Grounding

- Qdrant
- LangChain text splitters
- Ollama embeddings

### Document and File Processing

- PyPDF2
- PyMuPDF
- python-docx
- python-pptx
- openpyxl
- pandas

### Website and Content Extraction

- requests
- BeautifulSoup
- youtube-transcript-api

### Media and Audio

- MoviePy
- faster-whisper
- Pillow

### Voice Output

- Gemini TTS
- ElevenLabs
- gTTS
- Browser SpeechSynthesis

---

## Repository Structure

```text
SARVABODH.AI/
|-- app.py
|-- README.md
|-- requirements.txt
|-- Dockerfile
|-- docker-compose.yml
|-- apt.txt
|-- .streamlit/
|   `-- config.toml
|-- brand_logo.png
|-- right_panel_bg.jpeg
|-- LICENSE
|-- .dockerignore
`-- .gitignore
```

---

## Local Setup

### Prerequisites

- Python 3.12 or newer
- `pip`
- FFmpeg
- Optional local Ollama installation
- Optional API keys for OpenRouter, Groq, Gemini, and ElevenLabs

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## Docker Deployment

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

### Compose

```bash
set IMAGE_NAME=shashwatmishra062/sarvabodh-ai:latest
docker compose up --build
```

### Docker Hub

```bash
docker login
docker build -t shashwatmishra062/sarvabodh-ai:latest .
docker push shashwatmishra062/sarvabodh-ai:latest
```

---

## Environment Configuration

The application reads configuration from:

- `.env`
- Streamlit secrets
- runtime environment variables

### Core Model Settings

| Variable | Purpose | Example |
|---|---|---|
| `OLLAMA_HOST` | Local Ollama URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Preferred local chat model | `gemma3:4b` |
| `OLLAMA_EMBED_MODEL` | Preferred embedding model | `nomic-embed-text` |
| `OPENROUTER_API_KEY` | OpenRouter access | `...` |
| `OPENROUTER_MODELS` | OpenRouter model list | `meta-llama/...` |
| `GROQ_API_KEY` | Groq access | `...` |
| `GROQ_MODELS` | Groq model list | `llama-3.1-8b-instant,...` |
| `QDRANT_URL` | Qdrant service URL | `http://qdrant:6333` |
| `LANGGRAPH_SQLITE_PATH` | LangGraph checkpoint path | `/app/.runtime/langgraph_state.db` |

### Voice Settings

| Variable | Purpose | Example |
|---|---|---|
| `GEMINI_API_KEY` | Gemini TTS key | `...` |
| `GEMINI_TTS_MODEL` | Gemini speech model | `gemini-3.1-flash-tts-preview` |
| `GEMINI_TTS_VOICE` | Gemini voice | `Charon` |
| `ELEVENLABS_API_KEY` | ElevenLabs key | `...` |
| `ELEVEN_LAB_API_KEY` | Alias for ElevenLabs key | `...` |
| `ELEVENLABS_BASE_URL` | ElevenLabs endpoint | `https://api.elevenlabs.io` |
| `ELEVENLABS_TTS_MODEL` | ElevenLabs model | `eleven_multilingual_v2` |
| `ELEVENLABS_VOICE_ID` | Fixed voice ID | `...` |
| `ELEVENLABS_OUTPUT_FORMAT` | Audio format | `mp3_44100_128` |

---

## Supported Inputs

### Documents

- `PDF`
- `DOCX`
- `PPTX`
- `XLSX`
- `TXT`

### Media

- `MP4`
- `AVI`
- `MOV`

### Web

- public URLs
- YouTube video URLs

### Prompts

- conversational prompts
- contextual document questions
- contextual website questions
- video and frame-based questions
- translation requests
- SQL requests
- research questions

---

## Known Constraints

- Exact pixel-perfect PDF translation fidelity cannot be guaranteed because PDF is not a fully editable source format
- PDF translation aims for strong layout preservation, not mathematical identity
- Voice quality depends on configured providers and browser playback support
- Cloud failover requires valid external API credentials
- The application is still primarily centered around one large `app.py` file

---

## Roadmap

- Modularize `app.py` into domain-specific packages
- Add automated tests for retrieval, translation, and media pipelines
- Expand PDF fidelity with richer layout-aware replacement heuristics
- Add source previews and richer citations across more workflows
- Add persistent conversation storage beyond the Streamlit session
- Add provider health indicators inside the UI

---

## Demo

<p align="center">
  <a href="https://youtu.be/A2i7E-u_wKs">
    <img src="https://img.youtube.com/vi/A2i7E-u_wKs/0.jpg" alt="SARVABODH.AI demo video" width="900" />
  </a>
</p>

---

## Author

**Shashwat Mishra**

- Builder of SARVABODH.AI
- Focused on AI systems, robotics, automation, and intelligent product engineering

---

## License

This project is licensed under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
