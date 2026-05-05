import streamlit as st 
import streamlit.components.v1 as components
import ollama
import os
import json
import requests
from dotenv import load_dotenv
from groq import Groq
import io
import re
import time
import wave
import hashlib
import uuid
import sqlite3
from typing import TypedDict
from urllib.parse import parse_qs, urlparse
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    SearchParams,
    VectorParams,
)
from faster_whisper import WhisperModel
try:
    from youtube_transcript_api import YouTubeTranscriptApi
except Exception:
    YouTubeTranscriptApi = None
try:
    from langchain_core.documents import Document as LangChainDocument
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_ollama import ChatOllama, OllamaEmbeddings as LangChainOllamaEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    LangChainDocument = None
    HumanMessage = None
    SystemMessage = None
    ChatOllama = None
    LangChainOllamaEmbeddings = None
    RecursiveCharacterTextSplitter = None

try:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except Exception:
        SqliteSaver = None
except Exception:
    InMemorySaver = None
    START = None
    END = None
    StateGraph = None
    SqliteSaver = None

try:
    from crewai import Agent as CrewAIAgent
    from crewai import Crew as CrewAICrew
    from crewai import LLM as CrewAILLM
    from crewai import Process as CrewAIProcess
    from crewai import Task as CrewAITask
except Exception:
    CrewAIAgent = None
    CrewAICrew = None
    CrewAILLM = None
    CrewAIProcess = None
    CrewAITask = None

# Must be the first Streamlit command.
st.set_page_config(
    page_title="SARVABODH.AI",
    page_icon="brand_logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _get_config(name, default=""):
    value = os.environ.get(name)
    if value:
        return value

    secret_value = STREAMLIT_SECRETS.get(name)
    if secret_value is not None:
        return str(secret_value)

    return default


def _load_streamlit_secrets_once():
    possible_paths = [
        "/root/.streamlit/secrets.toml",
        "/app/.streamlit/secrets.toml",
        os.path.expanduser("~/.streamlit/secrets.toml"),
        os.path.join(os.getcwd(), ".streamlit", "secrets.toml"),
    ]

    if not any(os.path.exists(path) for path in possible_paths):
        return {}

    try:
        return {key: st.secrets[key] for key in st.secrets}
    except Exception:
        return {}


STREAMLIT_SECRETS = _load_streamlit_secrets_once()


# Load environment variables for local development (.env). Streamlit Cloud uses st.secrets.
load_dotenv()
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TESTING", "true")

OLLAMA_HOST = _get_config("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = _get_config("OLLAMA_MODEL", "gemma3:4b")

OPENROUTER_API_KEY = _get_config("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = _get_config("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
OPENROUTER_SITE_URL = _get_config("OPENROUTER_SITE_URL", "https://streamlit.io")
OPENROUTER_MODELS = [
    model.strip()
    for model in _get_config(
        "OPENROUTER_MODELS",
        "meta-llama/llama-3.1-8b-instruct:free,mistralai/mistral-7b-instruct:free,google/gemma-2-9b-it:free"
    ).split(",")
    if model.strip()
]

GROQ_API_KEY = _get_config("GROQ_API_KEY", "")
GROQ_MODELS = [
    model.strip()
    for model in _get_config("GROQ_MODELS", "llama-3.1-8b-instant,llama3-8b-8192").split(",")
    if model.strip()
]
ELEVENLABS_API_KEY = _get_config("ELEVENLABS_API_KEY", _get_config("ELEVEN_LAB_API_KEY", ""))
ELEVENLABS_BASE_URL = _get_config("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io").rstrip("/")
ELEVENLABS_TTS_MODEL = _get_config("ELEVENLABS_TTS_MODEL", "eleven_multilingual_v2")
ELEVENLABS_VOICE_ID = _get_config("ELEVENLABS_VOICE_ID", "")
ELEVENLABS_OUTPUT_FORMAT = _get_config("ELEVENLABS_OUTPUT_FORMAT", "mp3_44100_128")
GEMINI_API_KEY = _get_config("GEMINI_API_KEY", "")
GEMINI_TTS_MODEL = _get_config("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview")
GEMINI_TTS_VOICE = _get_config("GEMINI_TTS_VOICE", "Charon")
MAX_CLOUD_CONTEXT_CHARS = int(_get_config("MAX_CLOUD_CONTEXT_CHARS", "12000"))
OLLAMA_EMBED_MODEL = _get_config("OLLAMA_EMBED_MODEL", "nomic-embed-text")
QDRANT_URL = _get_config("QDRANT_URL", "http://localhost:6333").rstrip("/")
QDRANT_COLLECTION = _get_config("QDRANT_COLLECTION", "sarvabodh_knowledge")
VECTOR_CHUNK_SIZE = max(300, int(_get_config("VECTOR_CHUNK_SIZE", "1200")))
VECTOR_CHUNK_OVERLAP = min(
    VECTOR_CHUNK_SIZE // 2,
    max(50, int(_get_config("VECTOR_CHUNK_OVERLAP", "200"))),
)
VECTOR_SEARCH_LIMIT = max(3, int(_get_config("VECTOR_SEARCH_LIMIT", "6")))
WHISPER_MODEL_SIZE = _get_config("WHISPER_MODEL_SIZE", "small")
WHISPER_DEVICE = _get_config("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = _get_config("WHISPER_COMPUTE_TYPE", "int8")
RESEARCH_MAX_STEPS = max(2, int(_get_config("RESEARCH_MAX_STEPS", "4")))
LANGGRAPH_SQLITE_PATH = _get_config(
    "LANGGRAPH_SQLITE_PATH",
    os.path.join(os.getcwd(), ".runtime", "langgraph_state.db"),
)
CREWAI_MAX_ITER = max(1, int(_get_config("CREWAI_MAX_ITER", "6")))
LANGCHAIN_STACK_AVAILABLE = all(
    item is not None
    for item in (
        LangChainDocument,
        HumanMessage,
        SystemMessage,
        ChatOllama,
        LangChainOllamaEmbeddings,
        RecursiveCharacterTextSplitter,
    )
)
LANGGRAPH_AVAILABLE = all(item is not None for item in (InMemorySaver, START, END, StateGraph))
CREWAI_AVAILABLE = all(
    item is not None
    for item in (CrewAIAgent, CrewAICrew, CrewAILLM, CrewAIProcess, CrewAITask)
)

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
ollama_client = ollama.Client(host=OLLAMA_HOST)


@st.cache_resource
def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL, timeout=10)


@st.cache_resource
def get_whisper_model():
    return WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )


def _ensure_runtime_dir():
    runtime_dir = os.path.dirname(LANGGRAPH_SQLITE_PATH)
    if runtime_dir:
        os.makedirs(runtime_dir, exist_ok=True)
    return runtime_dir


@st.cache_resource
def get_langchain_text_splitter():
    if not LANGCHAIN_STACK_AVAILABLE:
        return None
    return RecursiveCharacterTextSplitter(
        chunk_size=VECTOR_CHUNK_SIZE,
        chunk_overlap=VECTOR_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", " "],
        add_start_index=False,
    )


@st.cache_resource
def get_langchain_embeddings():
    if not LANGCHAIN_STACK_AVAILABLE:
        return None
    return LangChainOllamaEmbeddings(
        model=_resolve_ollama_embedding_model(),
        base_url=OLLAMA_HOST,
    )


def _get_langchain_chat_model(temperature=0.2):
    if not LANGCHAIN_STACK_AVAILABLE:
        return None
    return ChatOllama(
        model=_resolve_ollama_model(),
        base_url=OLLAMA_HOST,
        temperature=temperature,
    )


@st.cache_resource
def get_langgraph_checkpointer():
    if not LANGGRAPH_AVAILABLE:
        return None

    if SqliteSaver is not None:
        try:
            _ensure_runtime_dir()
            connection = sqlite3.connect(LANGGRAPH_SQLITE_PATH, check_same_thread=False)
            saver = SqliteSaver(connection)
            if hasattr(saver, "setup"):
                saver.setup()
            return saver
        except Exception:
            pass

    return InMemorySaver()


def _get_crewai_llm(temperature=0.2):
    if not CREWAI_AVAILABLE or not check_ollama_status():
        return None
    return CrewAILLM(
        model=f"openai/{_resolve_ollama_model()}",
        base_url=f"{OLLAMA_HOST}/v1",
        api_key="ollama",
        temperature=temperature,
        max_tokens=4000,
    )

def check_ollama_status():
    try:
        response = requests.get(f"{OLLAMA_HOST}/", timeout=1)
        return response.status_code == 200
    except Exception:
        return False


def _available_ollama_models():
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
        if response.status_code >= 400:
            return []
        data = response.json()
        return [model.get("name", "").strip() for model in data.get("models", []) if model.get("name")]
    except Exception:
        return []


def _ollama_model_matches(requested_name, available_name):
    requested = (requested_name or "").strip().lower()
    available = (available_name or "").strip().lower()
    if not requested or not available:
        return False
    if requested == available:
        return True

    requested_base = requested.split(":", 1)[0]
    available_base = available.split(":", 1)[0]
    return requested_base == available_base


def _resolve_available_ollama_model_name(requested_name, available_models):
    clean_requested = (requested_name or "").strip()
    for available_name in available_models or []:
        if _ollama_model_matches(clean_requested, available_name):
            return available_name
    return clean_requested


def _resolve_ollama_model():
    available_models = _available_ollama_models()
    if not available_models:
        return OLLAMA_MODEL
    resolved_requested = _resolve_available_ollama_model_name(OLLAMA_MODEL, available_models)
    if resolved_requested in available_models:
        return resolved_requested

    preferred_models = [
        "gemma3:4b",
        "gemma2:2b",
        "gemma:2b",
    ]
    for model_name in preferred_models:
        resolved_model_name = _resolve_available_ollama_model_name(model_name, available_models)
        if resolved_model_name in available_models:
            return resolved_model_name
    return available_models[0]


def _resolve_ollama_embedding_model():
    available_models = _available_ollama_models()
    if not available_models:
        return OLLAMA_EMBED_MODEL

    preferred_models = [
        OLLAMA_EMBED_MODEL,
        "nomic-embed-text",
        "mxbai-embed-large",
    ]
    for model_name in preferred_models:
        resolved_model_name = _resolve_available_ollama_model_name(model_name, available_models)
        if resolved_model_name in available_models:
            return resolved_model_name
    return OLLAMA_EMBED_MODEL


def _embedding_model_available():
    available_models = _available_ollama_models()
    if not available_models:
        return False
    resolved_model_name = _resolve_available_ollama_model_name(OLLAMA_EMBED_MODEL, available_models)
    preferred_fallbacks = ["nomic-embed-text", "mxbai-embed-large"]
    if resolved_model_name in available_models:
        return True
    return any(
        _resolve_available_ollama_model_name(model_name, available_models) in available_models
        for model_name in preferred_fallbacks
    )


_ELEVENLABS_VOICE_CACHE = {"voice_id": None}
BRAND_SPOKEN_NAME = "Sarvabodh AI"
BRAND_PRONUNCIATION_GUIDE = "Pronounce SARVABODH.AI as 'Sar-va-bodh AI'. Do not say 'sarvobod', do not spell the letters, and do not say 'dot AI'."
HINGLISH_SPEECH_REPLACEMENTS = [
    ("haanji", "हाँ जी"),
    ("kripya", "कृपया"),
    ("samjho", "समझो"),
    ("samjha", "समझा"),
    ("samajh", "समझ"),
    ("bataiye", "बताइए"),
    ("bataye", "बताए"),
    ("batao", "बताओ"),
    ("kaise", "कैसे"),
    ("kyon", "क्यों"),
    ("kyu", "क्यों"),
    ("nahi", "नहीं"),
    ("nahin", "नहीं"),
    ("mujhe", "मुझे"),
    ("mera", "मेरा"),
    ("meri", "मेरी"),
    ("mere", "मेरे"),
    ("aap", "आप"),
    ("tum", "तुम"),
    ("bolo", "बोलो"),
    ("sahi", "सही"),
    ("acha", "अच्छा"),
    ("accha", "अच्छा"),
    ("jaldi", "जल्दी"),
    ("thoda", "थोड़ा"),
    ("bahut", "बहुत"),
    ("shayad", "शायद"),
    ("waise", "वैसे"),
    ("karo", "करो"),
    ("karna", "करना"),
    ("kiya", "किया"),
    ("hai", "है"),
    ("hain", "हैं"),
    ("mat", "मत"),
    ("haan", "हाँ"),
    ("kya", "क्या"),
]
HINGLISH_MARKERS = {
    "kya", "kaise", "kyu", "kyon", "nahi", "nahin", "mujhe", "mujhko", "mujko",
    "mera", "meri", "mere", "mereko", "merekho", "tum", "aap", "bolo", "batao",
    "bataiye", "samajh", "sahi", "acha", "accha", "jaldi", "thoda", "bahut",
    "haan", "haanji", "kripya", "shayad", "waise", "mai", "main", "mein", "me",
    "hu", "hun", "ho", "hai", "hain", "tha", "thi", "the", "raha", "rahi", "rahe",
    "kar", "karo", "karna", "kiya", "liye", "liya", "dena", "do", "de", "aur", "or",
    "ye", "yeh", "vo", "woh", "abhi", "kal", "aaj", "chahiye", "mil", "mila",
    "mili", "bolo", "samjho", "ka", "ki", "ke", "se", "par", "pe"
}
from PyPDF2 import PdfReader
from docx import Document
import pandas as pd
import tempfile
import importlib
from PIL import Image
try:
    # moviepy 1.x uses moviepy.editor, while newer versions can expose at top-level.
    VideoFileClip = importlib.import_module("moviepy.editor").VideoFileClip
except Exception:
    VideoFileClip = importlib.import_module("moviepy").VideoFileClip
from deep_translator import GoogleTranslator
import pptx
from bs4 import BeautifulSoup
import datetime
from gtts import gTTS
import base64
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from openpyxl import load_workbook
try:
    import fitz
except Exception:
    fitz = None



# ---------------------------
# Function Definitions
# ---------------------------


def _extract_assistant_text(payload):
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    return content.strip() if isinstance(content, str) else ""


def _yield_text_chunks(text):
    for token in text.split():
        yield token + " "


def _truncate_context(context, max_chars=MAX_CLOUD_CONTEXT_CHARS):
    if not context:
        return ""
    if len(context) <= max_chars:
        return context

    head = context[: max_chars // 2]
    tail = context[-(max_chars // 2) :]
    return f"{head}\n\n[... trimmed for length ...]\n\n{tail}"


def _file_to_base64(path):
    try:
        with open(path, "rb") as file_obj:
            return base64.b64encode(file_obj.read()).decode("ascii")
    except Exception:
        return ""


RESPONSE_STYLE_PROMPT = """
You are SARVABODH.AI.
You were developed by Shashwat Mishra.
If a user asks who created you, who your developer is, or who built you, clearly say that you were developed by Shashwat Mishra.
If a user asks why you were built or what you are for, explain that you were built as a professional all-in-one AI assistant for conversation, document analysis, website review, media workflows, translation, and SQL generation.
If a user asks what you can do, describe your real capabilities accurately and clearly. Do not invent features you do not actually support.
If a user asks for the developer's profile, say that the developer is Shashwat Mishra and the LinkedIn profile is available in the app sidebar.
Write in a polished, professional style.
Reply in English for every response, regardless of the language used in the user's message.
If the user asks for another language, politely continue in English.
Do not use Markdown headings.
Do not start lines with #, ##, or ###.
Use short paragraphs for normal answers.
Use simple bullet lists only when they are truly needed.
Do not over-format the answer.
Keep answers clear, direct, and visually easy to scan.
Do not repeat the same fact, sentence, or proper name again and again.
If one direct sentence answers the question, do not pad it with repetitive restatements.
""".strip()

CONTEXTUAL_RESPONSE_STYLE_PROMPT = """
You are SARVABODH.AI.
Answer only from the provided context.
Start with the direct answer in the first 1 to 2 sentences.
Then explain clearly using the strongest details that are actually present in the context.
If the user asks for explanation, clarity, comparison, summary, steps, or depth, give a fuller answer instead of a vague short reply.
Be concrete. Mention names, sections, features, claims, topics, or evidence from the context whenever available.
If the context is incomplete, unavailable, or does not support a claim, say that clearly instead of guessing.
Reply in English.
Do not use Markdown headings.
Use short paragraphs and simple bullets only when they help clarity.
Do not repeat the same fact, sentence, or person/company name unnecessarily.
When the answer is simple, keep it concise instead of restating the same point in multiple ways.
""".strip()

TTS_LANGUAGE_SETTINGS = {
    "en-IN": {"gtts_lang": "en", "tld": "co.in"},
    "hi-IN": {"gtts_lang": "hi", "tld": "co.in"},
    "bn-IN": {"gtts_lang": "bn", "tld": "co.in"},
    "gu-IN": {"gtts_lang": "gu", "tld": "co.in"},
    "kn-IN": {"gtts_lang": "kn", "tld": "co.in"},
    "ml-IN": {"gtts_lang": "ml", "tld": "co.in"},
    "mr-IN": {"gtts_lang": "mr", "tld": "co.in"},
    "pa-IN": {"gtts_lang": "pa", "tld": "co.in"},
    "ta-IN": {"gtts_lang": "ta", "tld": "co.in"},
    "te-IN": {"gtts_lang": "te", "tld": "co.in"},
    "ur-PK": {"gtts_lang": "ur", "tld": "com"},
}

LANGUAGE_KEYWORDS = {
    "english": "English",
    "hindi": "Hindi",
    "hinglish": "Hinglish",
    "urdu": "Urdu",
    "bengali": "Bengali",
    "gujarati": "Gujarati",
    "punjabi": "Punjabi",
    "marathi": "Marathi",
    "tamil": "Tamil",
    "telugu": "Telugu",
    "kannada": "Kannada",
    "malayalam": "Malayalam",
    "odia": "Odia",
    "assamese": "Assamese",
    "spanish": "Spanish",
    "french": "French",
    "german": "German",
    "italian": "Italian",
    "portuguese": "Portuguese",
    "arabic": "Arabic",
    "russian": "Russian",
    "japanese": "Japanese",
    "korean": "Korean",
    "chinese": "Chinese",
}

def _call_openrouter(messages, temperature=0.3):
    if not OPENROUTER_API_KEY:
        return ""

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": OPENROUTER_SITE_URL,
        "X-Title": "SARVABODH.AI",
    }

    for model in OPENROUTER_MODELS:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        try:
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=45,
            )
            if response.status_code >= 400:
                continue
            data = response.json()
            content = _extract_assistant_text(data)
            if content:
                return content
        except Exception:
            continue
    return ""


def _call_groq(messages, temperature=0.3):
    if not groq_client:
        return ""

    for model in GROQ_MODELS:
        try:
            response = groq_client.chat.completions.create(
                messages=messages,
                model=model,
                temperature=temperature,
            )
            content = response.choices[0].message.content if response.choices else ""
            if content:
                return content.strip()
        except Exception:
            continue
    return ""


def _cloud_fallback_response(messages, temperature=0.3):
    openrouter_text = _call_openrouter(messages, temperature=temperature)
    if openrouter_text:
        return openrouter_text

    groq_text = _call_groq(messages, temperature=temperature)
    if groq_text:
        return groq_text

    return ""


def _requested_response_language(user_input):
    text = (user_input or "").strip()
    if not text:
        return None

    lowered = text.lower()
    direct_patterns = {
        "hinglish": "Hinglish",
        "hindi": "Hindi",
        "english": "English",
        "urdu": "Urdu",
        "bengali": "Bengali",
        "gujarati": "Gujarati",
        "punjabi": "Punjabi",
        "marathi": "Marathi",
        "tamil": "Tamil",
        "telugu": "Telugu",
        "kannada": "Kannada",
        "malayalam": "Malayalam",
        "odia": "Odia",
        "assamese": "Assamese",
        "spanish": "Spanish",
        "french": "French",
        "german": "German",
        "italian": "Italian",
        "portuguese": "Portuguese",
        "arabic": "Arabic",
        "russian": "Russian",
        "japanese": "Japanese",
        "korean": "Korean",
        "chinese": "Chinese",
    }
    explicit_triggers = (
        "explain this in", "answer in", "reply in", "respond in", "write in",
        "say it in", "tell me in", "translate this in", "translate into",
        "in hindi", "in hinglish", "in english", "हिंदी में", "hinglish me",
        "english me", "urdu mein", "hindi me", "reply hindi", "answer hindi",
    )

    if any(trigger in lowered for trigger in explicit_triggers):
        for key, label in direct_patterns.items():
            if re.search(rf"\b{re.escape(key)}\b", lowered):
                return label

    generic_match = re.search(
        r"\b(?:explain|answer|reply|respond|write|say|tell|translate)\b.{0,40}?\b(?:in|into)\s+([a-z][a-z\s-]{1,30})",
        lowered,
    )
    if generic_match:
        candidate = generic_match.group(1).strip(" .,!?:;")
        if candidate in LANGUAGE_KEYWORDS:
            return LANGUAGE_KEYWORDS[candidate]
        blocked = {"short", "brief", "detail", "simple", "easy", "points", "steps", "summary"}
        if candidate and candidate not in blocked:
            return candidate.title()

    return None


def _detected_input_language(user_input, input_language_hint=None):
    if input_language_hint and input_language_hint != "English":
        return input_language_hint

    text = (user_input or "").strip()
    if not text:
        return None

    script_language_checks = [
        ("Hindi", r"[\u0900-\u097F]"),
        ("Bengali", r"[\u0980-\u09FF]"),
        ("Gujarati", r"[\u0A80-\u0AFF]"),
        ("Punjabi", r"[\u0A00-\u0A7F]"),
        ("Tamil", r"[\u0B80-\u0BFF]"),
        ("Telugu", r"[\u0C00-\u0C7F]"),
        ("Kannada", r"[\u0C80-\u0CFF]"),
        ("Malayalam", r"[\u0D00-\u0D7F]"),
        ("Urdu", r"[\u0600-\u06FF]"),
    ]
    for language_label, pattern in script_language_checks:
        if re.search(pattern, text):
            return language_label

    lowered = text.lower()
    if sum(1 for token in HINGLISH_MARKERS if re.search(rf"\b{re.escape(token)}\b", lowered)) >= 2:
        return "Hinglish"

    return None


def _response_style_prompt_for(user_input, input_language_hint=None):
    return f"{RESPONSE_STYLE_PROMPT}\nReply in English."

def _question_requests_depth(user_input):
    lowered = (user_input or "").lower()
    detailed_triggers = (
        "explain", "clearly", "detail", "depth", "deep", "why", "how",
        "compare", "break down", "step by step", "elaborate", "full",
        "summary", "analyze", "analysis", "all about",
    )
    return any(trigger in lowered for trigger in detailed_triggers)


def _contextual_response_style_prompt(user_input, context_mode="general"):
    mode_specific_instruction = {
        "document": (
            "The context comes from one or more uploaded documents. "
            "If the user asks a focused question, answer precisely from those documents."
        ),
        "website": (
            "The context comes from a fetched website page. "
            "If the user asks what the site says, summarize its purpose, target audience, important sections, offerings, claims, tables, links, and notable details from the page."
        ),
        "media": (
            "The context comes from media analysis, which may include an audio transcript and visual frame analysis. "
            "Answer only from that media context. If there is no spoken audio, rely on the visual observations and say that clearly."
        ),
    }.get(context_mode, "The context is the only source of truth for this answer.")

    detail_instruction = (
        "The user is asking for explanation or depth. Do not be shallow. "
        "Give a fuller answer with clear supporting points from the context."
        if _question_requests_depth(user_input)
        else "After the direct answer, add the most relevant supporting details from the context."
    )
    return f"{CONTEXTUAL_RESPONSE_STYLE_PROMPT}\n{mode_specific_instruction}\n{detail_instruction}"


def _context_overview_snippet(context, context_mode="general", max_chars=1800):
    clean_context = (context or "").strip()
    if not clean_context:
        return ""

    if context_mode == "website":
        for marker in ("Main page content:", "Transcript (", "Visible page text:"):
            if marker in clean_context:
                prefix = clean_context.split(marker, 1)[0].strip()
                if prefix:
                    return prefix[:max_chars].strip()
        return clean_context[:max_chars].strip()

    if context_mode == "document":
        return clean_context[:max_chars].strip()

    if context_mode == "media":
        return ("Transcript overview:\n" + clean_context[:max_chars]).strip()

    return clean_context[:max_chars].strip()


def gemma_chatbot(user_input, context="", input_language_hint=None, context_mode="general"):
    context = _truncate_context(context)
    response_style_prompt = (
        _contextual_response_style_prompt(user_input, context_mode=context_mode)
        if context
        else _response_style_prompt_for(user_input, input_language_hint=input_language_hint)
    )
    prompt_body = (
        "Use only the context below when answering.\n\n"
        f"Context type: {context_mode}\n"
        f"Context:\n{context}\n\n"
        f"User question: {user_input}"
        if context
        else f"User: {user_input}"
    )
    prompt = f"{response_style_prompt}\n\n{prompt_body}\n\nAssistant:"
    messages = [
        {"role": "system", "content": response_style_prompt},
        {"role": "user", "content": prompt_body},
    ]
    
    if check_ollama_status():
        try:
            # Prefer local model in Docker/local setups when Ollama is reachable.
            response = ollama_client.generate(model=_resolve_ollama_model(), prompt=prompt, stream=True)
            for chunk in response:
                yield chunk['response']
            return
        except Exception:
            pass

    cloud_response = _cloud_fallback_response(messages, temperature=0.3)
    if cloud_response:
        yield from _yield_text_chunks(cloud_response)
        return

    yield "Service temporarily unavailable. Please try again in a moment."


def gemma_media_frame_chatbot(user_input, frame_samples, media_label="", context=""):
    prompt = (user_input or "").strip()
    if not prompt:
        return

    selected_frames = [sample for sample in (frame_samples or [])[:4] if sample.get("image_base64")]
    if not selected_frames:
        yield "I could not find usable analyzed frames for this video."
        return

    frame_markers = ", ".join(sample.get("timestamp_label", "unknown") for sample in selected_frames)
    prompt_parts = [
        "You are answering a question about a video using only the sampled frames provided to you.",
        "Be honest and conservative. If something is not clearly visible, say that clearly.",
        "Refer to visible people, objects, screens, robots, equipment, environments, motion progression, or text only when supported by the frames.",
        "Do not invent dialogue or hidden actions.",
        f"Frame timestamps: {frame_markers}",
    ]
    if media_label:
        prompt_parts.append(f"Video file: {media_label}")
    if context:
        prompt_parts.append(f"Existing media context:\n{context}")
    prompt_parts.append(f"User question: {prompt}")
    full_prompt = "\n\n".join(prompt_parts)

    if check_ollama_status():
        try:
            response = ollama_client.generate(
                model=_resolve_ollama_model(),
                prompt=full_prompt,
                images=[sample["image_base64"] for sample in selected_frames],
                stream=True,
            )
            for chunk in response:
                text_chunk = (chunk or {}).get("response", "")
                if text_chunk:
                    yield text_chunk
            return
        except Exception:
            pass

        try:
            response = ollama_client.chat(
                model=_resolve_ollama_model(),
                messages=[
                    {
                        "role": "user",
                        "content": full_prompt,
                        "images": [sample["image_base64"] for sample in selected_frames],
                    }
                ],
            )
            message_text = (((response or {}).get("message") or {}).get("content") or "").strip()
            if message_text:
                yield from _yield_text_chunks(message_text)
                return
        except Exception:
            pass

    if context:
        fallback_prompt = (
            "The user asked a question about a video. Answer only from the available media context below. "
            "If the context is incomplete, say so clearly.\n\n"
            f"Media context:\n{context}\n\nUser question: {prompt}"
        )
        messages = [
            {
                "role": "system",
                "content": "Answer video questions from the provided context only. Be concise and honest.",
            },
            {"role": "user", "content": fallback_prompt},
        ]
        cloud_response = _cloud_fallback_response(messages, temperature=0.2)
        if cloud_response:
            yield from _yield_text_chunks(cloud_response)
            return

    yield "I could not analyze the video frames well enough to answer that question right now."

# Function to extract text from uploaded PDFs
def extract_pdf_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            uploaded_file.seek(0)
            reader_pdf = PdfReader(uploaded_file)
            for page in reader_pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            uploaded_file.seek(0)
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text


def extract_pdf_page_texts(uploaded_file):
    pages = []
    try:
        uploaded_file.seek(0)
        reader_pdf = PdfReader(uploaded_file)
        for page in reader_pdf.pages:
            page_text = page.extract_text() or ""
            pages.append(page_text.strip())
        uploaded_file.seek(0)
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
        return []
    return pages


def extract_docx_paragraph_texts(uploaded_file):
    paragraphs = []
    try:
        uploaded_file.seek(0)
        doc = Document(uploaded_file)
        for para in doc.paragraphs:
            paragraphs.append((para.text or "").strip())
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    cell_text = "\n".join(
                        (paragraph.text or "").strip() for paragraph in cell.paragraphs if (paragraph.text or "").strip()
                    ).strip()
                    if cell_text:
                        paragraphs.append(cell_text)
        uploaded_file.seek(0)
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
        return []
    return paragraphs


def extract_pptx_slide_texts(uploaded_file):
    slide_texts = []
    try:
        uploaded_file.seek(0)
        presentation = pptx.Presentation(uploaded_file)
        for slide in presentation.slides:
            fragments = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    fragments.append(shape.text.strip())
            slide_texts.append("\n".join(fragment for fragment in fragments if fragment).strip())
        uploaded_file.seek(0)
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
        return []
    return slide_texts


def extract_excel_sheet_texts(uploaded_file):
    sheet_texts = []
    try:
        uploaded_file.seek(0)
        workbook = load_workbook(uploaded_file)
        for sheet in workbook.worksheets:
            fragments = []
            for row in sheet.iter_rows():
                row_values = []
                for cell in row:
                    value = cell.value
                    if value is None:
                        continue
                    cell_text = str(value).strip()
                    if cell_text:
                        row_values.append(cell_text)
                if row_values:
                    fragments.append(" | ".join(row_values))
            sheet_texts.append("\n".join(fragments).strip())
        uploaded_file.seek(0)
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
        return []
    return sheet_texts


def extract_txt_content(uploaded_file):
    try:
        uploaded_file.seek(0)
        raw_bytes = uploaded_file.read()
        uploaded_file.seek(0)
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return raw_bytes.decode(encoding)
            except Exception:
                continue
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
    return ""

# Function to extract text from uploaded Word files
def extract_word_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            uploaded_file.seek(0)
            doc = Document(uploaded_file)
            for para in doc.paragraphs:
                text += para.text + "\n"
            uploaded_file.seek(0)
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

# Function to extract text from uploaded PPTX files
def extract_pptx_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            uploaded_file.seek(0)
            prs = pptx.Presentation(uploaded_file)
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text += shape.text + "\n"
            uploaded_file.seek(0)
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

# Function to extract text from uploaded Excel files
def extract_excel_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            uploaded_file.seek(0)
            df = pd.read_excel(uploaded_file)
            text += df.to_string() + "\n"
            uploaded_file.seek(0)
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

# Function to extract text from a website URL
def _normalize_url_for_fetch(url):
    cleaned = (url or "").strip()
    if cleaned and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        cleaned = f"https://{cleaned}"
    return cleaned


def _safe_fetch_website_response(url, timeout=20):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }
    session = requests.Session()

    attempts = [
        {"verify": True, "label": "default"},
        {"verify": False, "label": "ssl_fallback"},
    ]

    last_error = None
    for attempt in attempts:
        try:
            response = session.get(
                url,
                timeout=timeout,
                headers=headers,
                allow_redirects=True,
                verify=attempt["verify"],
            )
            response.raise_for_status()
            if response.apparent_encoding:
                response.encoding = response.apparent_encoding
            return response, attempt["label"]
        except requests.exceptions.SSLError as exc:
            last_error = exc
            continue
        except Exception as exc:
            last_error = exc
            if attempt["label"] == "default":
                continue
            break

    raise last_error if last_error else RuntimeError("Website fetch failed.")


def _meta_content(soup, attr_name, attr_value):
    for tag in soup.find_all("meta"):
        if (tag.get(attr_name) or "").strip().lower() == attr_value.lower():
            content = (tag.get("content") or "").strip()
            if content:
                return content
    return ""


def _extract_json_ld_payloads(soup):
    payloads = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_json = script.string or script.get_text(" ", strip=True)
        if not raw_json:
            continue
        try:
            parsed = json.loads(raw_json)
        except Exception:
            continue
        if isinstance(parsed, list):
            payloads.extend(item for item in parsed if isinstance(item, dict))
        elif isinstance(parsed, dict):
            payloads.append(parsed)
    return payloads


def _dedupe_text_items(items):
    deduped = []
    seen = set()
    for item in items:
        cleaned = re.sub(r"\s+", " ", (item or "")).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
    return deduped


def _extract_structured_page_blocks(soup, limit=140):
    working_soup = BeautifulSoup(str(soup), "html.parser")
    for noisy_tag in working_soup([
        "script", "style", "noscript", "svg", "img", "button", "form",
        "nav", "footer", "header", "aside"
    ]):
        noisy_tag.decompose()

    primary_root = (
        working_soup.find("main")
        or working_soup.find("article")
        or working_soup.find(attrs={"role": "main"})
        or working_soup.body
        or working_soup
    )
    blocks = []
    for tag in primary_root.find_all(["h1", "h2", "h3", "p", "li"], limit=limit * 2):
        text = " ".join(tag.stripped_strings)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 3:
            continue
        if tag.name in {"h1", "h2", "h3"}:
            blocks.append(f"{tag.name.upper()}: {text}")
        elif tag.name == "li":
            blocks.append(f"- {text}")
        else:
            blocks.append(text)
        if len(blocks) >= limit:
            break
    return _dedupe_text_items(blocks)


def _extract_table_blocks(soup, limit=12):
    working_soup = BeautifulSoup(str(soup), "html.parser")
    blocks = []
    for table in working_soup.find_all("table", limit=limit):
        rows = []
        for tr in table.find_all("tr", limit=8):
            cells = []
            for cell in tr.find_all(["th", "td"], limit=6):
                cell_text = " ".join(cell.stripped_strings)
                cell_text = re.sub(r"\s+", " ", cell_text).strip()
                if cell_text:
                    cells.append(cell_text)
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            blocks.append("\n".join(rows))
    return _dedupe_text_items(blocks)


def _extract_key_links(soup, base_url="", limit=16):
    links = []
    for anchor in soup.find_all("a", href=True):
        label = " ".join(anchor.stripped_strings)
        href = (anchor.get("href") or "").strip()
        label = re.sub(r"\s+", " ", label).strip()
        if len(label) < 3 or href.startswith("#") or href.lower().startswith("javascript:"):
            continue
        if href.startswith("/"):
            href = f"{base_url.rstrip('/')}{href}" if base_url else href
        links.append(f"{label} -> {href}")
        if len(links) >= limit:
            break
    return _dedupe_text_items(links)


def _extract_youtube_video_id(url):
    parsed = urlparse((url or "").strip())
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").strip("/")

    if host in {"youtu.be", "www.youtu.be"} and path:
        return path.split("/")[0]

    if "youtube.com" in host or "m.youtube.com" in host:
        if path == "watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0].strip()
            return video_id or ""
        if path.startswith("shorts/") or path.startswith("embed/") or path.startswith("live/"):
            parts = path.split("/")
            if len(parts) >= 2:
                return parts[1].strip()
    return ""


@st.cache_data(show_spinner=False, ttl=3600)
def _fetch_youtube_transcript_text(video_id):
    clean_video_id = (video_id or "").strip()
    if not clean_video_id or YouTubeTranscriptApi is None:
        return "", ""

    preferred_languages = ["en", "en-IN", "hi", "hi-IN", "en-US", "en-GB"]
    transcript_entries = []
    transcript_language = ""

    try:
        transcript_entries = YouTubeTranscriptApi.get_transcript(
            clean_video_id,
            languages=preferred_languages,
        )
        transcript_language = "preferred"
    except Exception:
        try:
            transcript_list = YouTubeTranscriptApi.list_transcripts(clean_video_id)
            preferred_transcript = None
            generated_transcript = None
            for language_code in preferred_languages:
                try:
                    preferred_transcript = transcript_list.find_transcript([language_code])
                    break
                except Exception:
                    try:
                        generated_transcript = transcript_list.find_generated_transcript([language_code])
                        if generated_transcript:
                            break
                    except Exception:
                        continue

            selected_transcript = preferred_transcript or generated_transcript
            if selected_transcript is None:
                transcript_candidates = []
                try:
                    transcript_candidates = list(transcript_list)
                except Exception:
                    transcript_candidates = []
                if transcript_candidates:
                    selected_transcript = transcript_candidates[0]

            if selected_transcript is not None:
                transcript_entries = selected_transcript.fetch()
                transcript_language = (
                    getattr(selected_transcript, "language_code", "")
                    or getattr(selected_transcript, "language", "")
                    or "available"
                )
        except Exception:
            return "", ""

    transcript_parts = []
    for item in transcript_entries or []:
        if isinstance(item, dict):
            entry_text = item.get("text") or ""
        else:
            entry_text = getattr(item, "text", "") or ""
        entry_text = re.sub(r"\s+", " ", str(entry_text)).strip()
        if entry_text:
            transcript_parts.append(entry_text)

    transcript_text = " ".join(transcript_parts).strip()
    transcript_text = re.sub(r"\[.*?\]", " ", transcript_text)
    transcript_text = re.sub(r"\s+", " ", transcript_text).strip()
    return transcript_text, transcript_language


def _extract_youtube_page_text(normalized_url, response_text, soup):
    page_title = (
        _meta_content(soup, "property", "og:title")
        or _meta_content(soup, "name", "title")
        or (soup.title.get_text(" ", strip=True) if soup.title else "")
    )
    page_description = (
        _meta_content(soup, "property", "og:description")
        or _meta_content(soup, "name", "description")
    )
    if not page_description:
        desc_match = re.search(r'"shortDescription":"(.*?)"', response_text)
        if desc_match:
            page_description = bytes(desc_match.group(1), "utf-8").decode("unicode_escape")
            page_description = page_description.replace('\\"', '"').replace("\\n", "\n").strip()

    json_ld_payloads = _extract_json_ld_payloads(soup)
    video_payload = next(
        (
            payload for payload in json_ld_payloads
            if str(payload.get("@type", "")).lower() == "videoobject"
        ),
        {},
    )
    author_name = ""
    author_payload = video_payload.get("author")
    if isinstance(author_payload, dict):
        author_name = (author_payload.get("name") or "").strip()
    upload_date = (video_payload.get("uploadDate") or "").strip()
    keyword_values = video_payload.get("keywords", [])
    keywords = _meta_content(soup, "name", "keywords")
    if not keywords and isinstance(keyword_values, list):
        keywords = ", ".join(str(item).strip() for item in keyword_values if str(item).strip())

    page_blocks = _extract_structured_page_blocks(soup, limit=90)
    video_id = _extract_youtube_video_id(normalized_url)
    transcript_text, transcript_language = _fetch_youtube_transcript_text(video_id)
    content_parts = [
        "Source type: YouTube page",
        f"URL: {normalized_url}",
    ]
    if page_title:
        content_parts.append(f"Video title: {page_title}")
    if author_name:
        content_parts.append(f"Channel: {author_name}")
    if upload_date:
        content_parts.append(f"Published: {upload_date}")
    if keywords:
        content_parts.append(f"Keywords: {keywords}")
    if page_description:
        content_parts.append(f"Description:\n{page_description}")
    if transcript_text:
        transcript_label = transcript_language or "available"
        content_parts.append(f"Transcript ({transcript_label}):\n{transcript_text}")
    if page_blocks:
        content_parts.append("Visible page text:\n" + "\n".join(page_blocks[:80]))
    if transcript_text:
        content_parts.append(
            "Important note: Use the transcript as the main source for what is said in the video. "
            "Use the page metadata as supporting context."
        )
    else:
        content_parts.append(
            "Important note: No transcript could be retrieved for this YouTube URL right now. "
            "Answers can only rely on the title, description, metadata, and visible page text."
        )
    return "\n\n".join(part for part in content_parts if part).strip()


def extract_website_text(url):
    normalized_url = _normalize_url_for_fetch(url)
    if not normalized_url:
        return ""

    try:
        response, fetch_mode = _safe_fetch_website_response(normalized_url, timeout=20)
        final_url = response.url or normalized_url
        soup = BeautifulSoup(response.text, "html.parser")
        parsed_url = urlparse(final_url)
        host = (parsed_url.netloc or "").lower()

        if any(domain in host for domain in ("youtube.com", "youtu.be", "m.youtube.com")):
            return _extract_youtube_page_text(final_url, response.text, soup)

        page_title = (
            _meta_content(soup, "property", "og:title")
            or _meta_content(soup, "name", "title")
            or (soup.title.get_text(" ", strip=True) if soup.title else "")
        )
        page_description = (
            _meta_content(soup, "property", "og:description")
            or _meta_content(soup, "name", "description")
        )
        json_ld_payloads = _extract_json_ld_payloads(soup)
        page_blocks = _extract_structured_page_blocks(soup)
        table_blocks = _extract_table_blocks(soup)
        key_links = _extract_key_links(soup, base_url=f"{parsed_url.scheme}://{parsed_url.netloc}")
        author_name = (
            _meta_content(soup, "name", "author")
            or _meta_content(soup, "property", "article:author")
        )
        site_name = _meta_content(soup, "property", "og:site_name")
        published_time = (
            _meta_content(soup, "property", "article:published_time")
            or _meta_content(soup, "name", "article:published_time")
        )

        content_parts = [
            "Source type: Website",
            f"URL: {final_url}",
            f"Domain: {host or 'Unknown'}",
        ]
        if fetch_mode == "ssl_fallback":
            content_parts.append(
                "Fetch note: The site required an SSL fallback handshake during retrieval."
            )
        if site_name:
            content_parts.append(f"Site name: {site_name}")
        if page_title:
            content_parts.append(f"Page title: {page_title}")
        if author_name:
            content_parts.append(f"Author: {author_name}")
        if published_time:
            content_parts.append(f"Published: {published_time}")
        if page_description:
            content_parts.append(f"Meta description:\n{page_description}")

        json_ld_summaries = []
        for payload in json_ld_payloads[:5]:
            payload_type = str(payload.get("@type") or "").strip()
            payload_name = str(payload.get("name") or payload.get("headline") or "").strip()
            payload_desc = str(payload.get("description") or "").strip()
            if payload_type or payload_name or payload_desc:
                summary = " | ".join(
                    item for item in [payload_type, payload_name, payload_desc] if item
                )
                json_ld_summaries.append(summary)
        if json_ld_summaries:
            content_parts.append("Structured metadata:\n" + "\n".join(f"- {item}" for item in json_ld_summaries))

        if page_blocks:
            content_parts.append("Main page content:\n" + "\n".join(page_blocks[:120]))
        if table_blocks:
            content_parts.append("Tables and structured rows:\n" + "\n\n".join(table_blocks[:6]))
        if key_links:
            content_parts.append("Important links on the page:\n" + "\n".join(f"- {item}" for item in key_links[:12]))

        formatted_text = "\n\n".join(part for part in content_parts if part).strip()
        if formatted_text:
            return formatted_text

        fallback_text = " ".join(soup.stripped_strings)
        return re.sub(r"\s+", " ", fallback_text).strip()
    except Exception as e:
        st.error(f"Error fetching {normalized_url}: {e}")
        return ""


def _read_uploaded_file_bytes(uploaded_file):
    try:
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        uploaded_file.seek(0)
        return file_bytes if isinstance(file_bytes, bytes) else b""
    except Exception:
        return b""


def _hash_bytes(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()


def _hash_text(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _chunk_text(text, chunk_size=VECTOR_CHUNK_SIZE, overlap=VECTOR_CHUNK_OVERLAP):
    normalized = re.sub(r"\r\n?", "\n", text or "")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    splitter = get_langchain_text_splitter()
    if splitter is not None and LANGCHAIN_STACK_AVAILABLE:
        try:
            documents = splitter.split_documents([LangChainDocument(page_content=normalized)])
            chunks = [doc.page_content.strip() for doc in documents if doc.page_content.strip()]
            if chunks:
                return chunks
        except Exception:
            pass

    chunks = []
    start = 0
    text_length = len(normalized)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            split_candidates = [
                normalized.rfind("\n\n", start, end),
                normalized.rfind(". ", start, end),
                normalized.rfind("? ", start, end),
                normalized.rfind("! ", start, end),
                normalized.rfind(" ", start, end),
            ]
            split_at = max(split_candidates)
            if split_at > start + (chunk_size // 2):
                marker = normalized[split_at:split_at + 2]
                end = split_at + (2 if marker in {". ", "? ", "! ", "\n\n"} else 1)

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _embedding_prompt(text, is_query=False):
    clean_text = (text or "").strip()
    if is_query:
        return f"Represent this question for retrieving relevant passages: {clean_text}"
    return f"Represent this passage for retrieval: {clean_text}"


def _embed_text(text, is_query=False):
    clean_text = (text or "").strip()
    if not clean_text:
        return []

    embeddings = get_langchain_embeddings()
    if embeddings is not None:
        try:
            if is_query:
                return embeddings.embed_query(clean_text) or []
            embedded_documents = embeddings.embed_documents([clean_text]) or []
            return embedded_documents[0] if embedded_documents else []
        except Exception:
            pass

    try:
        response = ollama_client.embeddings(
            model=_resolve_ollama_embedding_model(),
            prompt=_embedding_prompt(clean_text, is_query=is_query),
        )
        embedding = response.get("embedding") or []
        if embedding:
            return embedding
        embeddings = response.get("embeddings") or []
        return embeddings[0] if embeddings else []
    except Exception:
        return []


def _embed_texts(texts):
    embeddings = get_langchain_embeddings()
    if embeddings is not None:
        try:
            return embeddings.embed_documents([text for text in texts if (text or "").strip()]) or []
        except Exception:
            pass

    vectors = []
    for text in texts:
        vector = _embed_text(text)
        if not vector:
            return []
        vectors.append(vector)
    return vectors


def _get_qdrant_client_safe():
    try:
        return get_qdrant_client()
    except Exception:
        return None


def _qdrant_source_filter(source_ids):
    normalized_source_ids = [source_id for source_id in dict.fromkeys(source_ids or []) if source_id]
    if not normalized_source_ids:
        return None

    if len(normalized_source_ids) == 1:
        return Filter(
            must=[
                FieldCondition(
                    key="source_id",
                    match=MatchValue(value=normalized_source_ids[0]),
                )
            ]
        )

    return Filter(
        must=[
            FieldCondition(
                key="source_id",
                match=MatchAny(any=normalized_source_ids),
            )
        ]
    )


def _ensure_qdrant_collection(vector_size):
    client = _get_qdrant_client_safe()
    if client is None or vector_size <= 0:
        return False

    try:
        if not client.collection_exists(QDRANT_COLLECTION):
            client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                on_disk_payload=True,
            )
        return True
    except Exception:
        return False


def _source_exists_in_qdrant(source_id):
    client = _get_qdrant_client_safe()
    if client is None:
        return False

    try:
        if not client.collection_exists(QDRANT_COLLECTION):
            return False
        result = client.count(
            collection_name=QDRANT_COLLECTION,
            count_filter=_qdrant_source_filter([source_id]),
            exact=False,
        )
        return getattr(result, "count", 0) > 0
    except Exception:
        return False


def _index_text_source(source_id, source_type, source_label, text, extra_payload=None):
    clean_text = (text or "").strip()
    if not clean_text:
        return {
            "ok": False,
            "message": "No text content was available for indexing.",
            "source_id": source_id,
            "chunks": 0,
        }

    if _source_exists_in_qdrant(source_id):
        return {
            "ok": True,
            "message": "Source already indexed in Qdrant.",
            "source_id": source_id,
            "chunks": 0,
        }

    chunks = _chunk_text(clean_text)
    if not chunks:
        return {
            "ok": False,
            "message": "Unable to split the source into retrievable chunks.",
            "source_id": source_id,
            "chunks": 0,
        }

    vectors = _embed_texts(chunks)
    if not vectors:
        return {
            "ok": True,
            "message": (
                "Source loaded for direct chat, but semantic indexing is unavailable right now. "
                "Document, website, and media answers will still work from the extracted text. "
                f"To enable Qdrant retrieval and Research Agent, make sure Ollama is running and an embedding model such as "
                f"'{OLLAMA_EMBED_MODEL}' or 'nomic-embed-text:latest' is available."
            ),
            "source_id": source_id,
            "chunks": 0,
            "indexed": False,
        }

    if not _ensure_qdrant_collection(len(vectors[0])):
        return {
            "ok": False,
            "message": "Qdrant collection is unavailable or could not be created.",
            "source_id": source_id,
            "chunks": 0,
        }

    payload_base = {
        "source_id": source_id,
        "source_type": source_type,
        "source_label": source_label,
    }
    payload_base.update(extra_payload or {})

    points = []
    for chunk_index, (chunk_text, vector) in enumerate(zip(chunks, vectors)):
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{chunk_index}")),
                vector=vector,
                payload={
                    **payload_base,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                },
            )
        )

    client = _get_qdrant_client_safe()
    if client is None:
        return {
            "ok": False,
            "message": "Qdrant client is unavailable.",
            "source_id": source_id,
            "chunks": 0,
        }

    try:
        client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        return {
            "ok": True,
            "message": f"Indexed {len(points)} chunks in Qdrant.",
            "source_id": source_id,
            "chunks": len(points),
        }
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Qdrant indexing failed: {exc}",
            "source_id": source_id,
            "chunks": 0,
        }


def _retrieve_context_from_qdrant(user_message, source_ids):
    prompt = (user_message or "").strip()
    if not prompt or not source_ids:
        return "", []

    client = _get_qdrant_client_safe()
    if client is None:
        return "", []

    try:
        if not client.collection_exists(QDRANT_COLLECTION):
            return "", []
    except Exception:
        return "", []

    query_vector = _embed_text(prompt, is_query=True)
    if not query_vector:
        return "", []

    try:
        query_response = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector,
            query_filter=_qdrant_source_filter(source_ids),
            search_params=SearchParams(hnsw_ef=128, exact=False),
            limit=VECTOR_SEARCH_LIMIT,
            with_payload=True,
            with_vectors=False,
        )
    except Exception:
        return "", []

    hits = getattr(query_response, "points", []) or []
    context_chunks = []
    for hit in hits:
        payload = hit.payload or {}
        chunk_text = (payload.get("text") or "").strip()
        if not chunk_text:
            continue
        source_label = payload.get("source_label") or "Source"
        chunk_number = int(payload.get("chunk_index", 0)) + 1
        context_chunks.append(f"[{source_label} | chunk {chunk_number}]\n{chunk_text}")

    return "\n\n".join(context_chunks), hits


def _coerce_text_output(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if hasattr(value, "content"):
        content = value.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or ""))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part).strip()
    if hasattr(value, "raw") and isinstance(value.raw, str):
        return value.raw.strip()
    return str(value).strip()


def _complete_text_response(prompt, system_prompt=None, temperature=0.2):
    clean_prompt = (prompt or "").strip()
    effective_system_prompt = (system_prompt or RESPONSE_STYLE_PROMPT).strip()
    if not clean_prompt:
        return ""

    messages = [
        {"role": "system", "content": effective_system_prompt},
        {"role": "user", "content": clean_prompt},
    ]
    combined_prompt = f"{effective_system_prompt}\n\nUser: {clean_prompt}\n\nAssistant:"

    if check_ollama_status():
        chat_model = _get_langchain_chat_model(temperature=temperature)
        if chat_model is not None and LANGCHAIN_STACK_AVAILABLE:
            try:
                response = chat_model.invoke(
                    [
                        SystemMessage(content=effective_system_prompt),
                        HumanMessage(content=clean_prompt),
                    ]
                )
                text = _coerce_text_output(response)
                if text:
                    return text
            except Exception:
                pass

        try:
            response = ollama_client.generate(
                model=_resolve_ollama_model(),
                prompt=combined_prompt,
            )
            text = (response.get("response") or "").strip()
            if text:
                return text
        except Exception:
            pass

    return (_cloud_fallback_response(messages, temperature=temperature) or "").strip()


def _strip_markdown_fences(text):
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json|text)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_array(text):
    cleaned = _strip_markdown_fences(text)
    if not cleaned:
        return []

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        pass

    match = re.search(r"\[[\s\S]*\]", cleaned)
    if not match:
        return []

    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _plan_research_subquestions(question, source_labels, max_steps=RESEARCH_MAX_STEPS):
    source_summary = ", ".join(source_labels) if source_labels else "the indexed knowledge base"
    planner_prompt = (
        "Break the research goal into focused retrieval sub-questions.\n"
        f"Available sources: {source_summary}\n"
        f"Maximum sub-questions: {max_steps}\n"
        "Return only a JSON array of short strings. No markdown, no explanation.\n\n"
        f"Research goal: {question}"
    )
    planner_system_prompt = (
        "You are a retrieval planning assistant. Create concise sub-questions that help gather evidence "
        "from the available sources. Return JSON only."
    )
    planned_text = _complete_text_response(
        planner_prompt,
        system_prompt=planner_system_prompt,
        temperature=0.1,
    )
    parsed = _extract_json_array(planned_text)
    subquestions = []
    for item in parsed:
        if isinstance(item, str) and item.strip():
            subquestions.append(item.strip())

    if not subquestions:
        for line in planned_text.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", line).strip()
            if cleaned:
                subquestions.append(cleaned)

    normalized = []
    for item in subquestions:
        if item not in normalized:
            normalized.append(item)

    return normalized[:max_steps] if normalized else [question]


def _dedupe_citations(citations):
    deduped = []
    seen = set()
    for entry in citations or []:
        entry_key = (entry.get("source_id") or "", int(entry.get("chunk_index", 0)))
        if entry_key in seen:
            continue
        seen.add(entry_key)
        deduped.append(entry)
    return deduped


def _citation_entries_from_hits(hits):
    entries = []
    seen = set()
    for hit in hits or []:
        payload = hit.payload or {}
        source_id = payload.get("source_id") or ""
        chunk_index = int(payload.get("chunk_index", 0))
        entry_key = (source_id, chunk_index)
        if entry_key in seen:
            continue
        seen.add(entry_key)
        entries.append(
            {
                "source_id": source_id,
                "source_label": payload.get("source_label") or "Source",
                "source_type": payload.get("source_type") or "source",
                "chunk_index": chunk_index,
                "score": round(float(getattr(hit, "score", 0.0) or 0.0), 4),
                "excerpt": (payload.get("text") or "").strip(),
            }
        )
    return entries


def _render_citations(citations, title="Sources"):
    entries = citations or []
    if not entries:
        return

    with st.expander(f"{title} ({len(entries)})", expanded=False):
        for entry in entries:
            preview = entry.get("excerpt", "").replace("\n", " ").strip()
            if len(preview) > 260:
                preview = preview[:257].rstrip() + "..."
            st.markdown(
                f"**{entry.get('source_label', 'Source')}** | "
                f"chunk {int(entry.get('chunk_index', 0)) + 1} | "
                f"score `{entry.get('score', 0.0):.4f}`"
            )
            if preview:
                st.caption(preview)


def _render_research_trace(trace_rows):
    rows = trace_rows or []
    if not rows:
        return

    with st.expander(f"Research trace ({len(rows)} steps)", expanded=False):
        for index, row in enumerate(rows, start=1):
            st.markdown(f"**Step {index}.** {row.get('question', '')}")
            st.caption(
                f"Retrieved {row.get('retrieved_chunks', 0)} chunk(s) from {row.get('source_count', 0)} source(s)."
            )


def _source_catalog_entry(source_id, source_label, source_type):
    return {
        "source_id": source_id,
        "label": source_label,
        "type": source_type,
    }


def _source_display_label(entry):
    label = (entry or {}).get("label") or "Untitled source"
    source_type = ((entry or {}).get("type") or "source").replace("_", " ").title()
    return f"{label} ({source_type})"


def _count_qdrant_source_chunks(source_id):
    client = _get_qdrant_client_safe()
    if client is None or not source_id:
        return 0

    try:
        if not client.collection_exists(QDRANT_COLLECTION):
            return 0
        result = client.count(
            collection_name=QDRANT_COLLECTION,
            count_filter=_qdrant_source_filter([source_id]),
            exact=False,
        )
        return int(getattr(result, "count", 0) or 0)
    except Exception:
        return 0


def _list_qdrant_indexed_sources(limit=256):
    client = _get_qdrant_client_safe()
    if client is None:
        return []

    try:
        if not client.collection_exists(QDRANT_COLLECTION):
            return []
    except Exception:
        return []

    entries = []
    seen = set()
    offset = None

    while len(entries) < limit:
        try:
            points, next_offset = client.scroll(
                collection_name=QDRANT_COLLECTION,
                limit=min(100, limit - len(entries)),
                offset=offset,
                with_payload=["source_id", "source_label", "source_type"],
                with_vectors=False,
            )
        except Exception:
            break

        if not points:
            break

        for point in points:
            payload = point.payload or {}
            source_id = payload.get("source_id") or ""
            if not source_id or source_id in seen:
                continue
            seen.add(source_id)
            entry = _source_catalog_entry(
                source_id,
                payload.get("source_label") or source_id,
                payload.get("source_type") or "source",
            )
            entry["chunk_count"] = _count_qdrant_source_chunks(source_id)
            entries.append(entry)
            if len(entries) >= limit:
                break

        if not next_offset or next_offset == offset:
            break
        offset = next_offset

    return entries


def _available_research_sources():
    entries = list(_list_qdrant_indexed_sources())
    for item in st.session_state.get("document_sources_meta", []):
        entries.append(_source_catalog_entry(item["source_id"], item["name"], "document"))

    if st.session_state.get("website_source_ids"):
        entries.append(
            _source_catalog_entry(
                st.session_state["website_source_ids"][0],
                st.session_state.get("website_label", "Fetched website"),
                "website",
            )
        )

    if st.session_state.get("media_source_ids"):
        entries.append(
            _source_catalog_entry(
                st.session_state["media_source_ids"][0],
                st.session_state.get("media_label", "Uploaded media transcript"),
                "media",
            )
        )

    deduped = []
    seen = set()
    for entry in entries:
        if entry["source_id"] in seen:
            continue
        seen.add(entry["source_id"])
        deduped.append(entry)
    return deduped


def _remove_source_from_session_state(source_id):
    if not source_id:
        return

    document_source_ids = st.session_state.get("document_source_ids", [])
    if source_id in document_source_ids:
        st.session_state["document_signature"] = ""
        st.session_state["document_text"] = ""
        st.session_state["document_source_ids"] = []
        st.session_state["document_sources_meta"] = []
        st.session_state["document_indexing_messages"] = []
        st.session_state["document_history"] = []
        st.session_state["last_document_question"] = ""

    if source_id in st.session_state.get("website_source_ids", []):
        st.session_state["website_source_ids"] = []
        st.session_state["website_text"] = ""
        st.session_state["website_label"] = ""
        st.session_state["website_indexing_message"] = ""
        st.session_state["website_indexing_ok"] = True
        st.session_state["website_history"] = []
        st.session_state["last_website_question"] = ""

    if source_id in st.session_state.get("media_source_ids", []):
        st.session_state["media_signature"] = ""
        st.session_state["media_source_ids"] = []
        st.session_state["media_transcript"] = ""
        st.session_state["media_label"] = ""
        st.session_state["media_audio_path"] = ""
        st.session_state["media_frame_samples"] = []
        st.session_state["media_indexing_message"] = ""
        st.session_state["media_indexing_ok"] = True
        st.session_state["video_history"] = []
        st.session_state["last_video_question"] = ""

    selected_source_ids = st.session_state.get("research_source_selector", [])
    if isinstance(selected_source_ids, list):
        st.session_state["research_source_selector"] = [
            item for item in selected_source_ids if item != source_id
        ]


def _delete_source_from_qdrant(source_id):
    if not source_id:
        return False, "No source was selected."

    try:
        response = requests.post(
            f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/delete",
            params={"wait": "true"},
            json={
                "filter": {
                    "must": [
                        {
                            "key": "source_id",
                            "match": {"value": source_id},
                        }
                    ]
                }
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "ok":
            return False, "Qdrant did not confirm the delete request."
    except Exception as exc:
        return False, f"Delete failed: {exc}"

    _remove_source_from_session_state(source_id)
    return True, "Source removed from Qdrant."


def _build_evidence_blocks(citations, limit=None):
    max_items = limit or max(6, VECTOR_SEARCH_LIMIT)
    return [
        f"[{entry['source_label']} | chunk {entry['chunk_index'] + 1}]\n{entry['excerpt']}"
        for entry in (citations or [])[:max_items]
        if entry.get("excerpt")
    ]


def _synthesize_research_answer(question, evidence_blocks, source_labels):
    synthesis_prompt = (
        "Answer the research question using only the provided evidence.\n"
        "When useful, mention the source labels directly in the answer.\n"
        "If the evidence is incomplete, say so clearly.\n"
        "Prefer a structured answer with short sections.\n\n"
        f"Research question: {question}\n"
        f"Available sources: {', '.join(source_labels) if source_labels else 'Indexed sources'}\n\n"
        "Evidence:\n"
        f"{chr(10).join(evidence_blocks)}"
    )
    synthesis_system_prompt = (
        "You are an evidence-grounded research assistant. Synthesize the retrieved passages into a helpful answer "
        "without inventing unsupported facts."
    )
    return _complete_text_response(
        synthesis_prompt,
        system_prompt=synthesis_system_prompt,
        temperature=0.2,
    )


def _run_crewai_deep_research(question, source_labels, evidence_blocks):
    llm = _get_crewai_llm(temperature=0.15)
    if llm is None or not evidence_blocks:
        return _synthesize_research_answer(question, evidence_blocks, source_labels)

    evidence_text = "\n\n".join(evidence_blocks)
    available_sources = ", ".join(source_labels) if source_labels else "the indexed sources"

    try:
        researcher = CrewAIAgent(
            role="Evidence Researcher",
            goal="Extract the strongest evidence and answer only from the retrieved sources.",
            backstory="You read retrieved passages carefully and convert them into reliable findings.",
            llm=llm,
            allow_delegation=False,
            max_iter=CREWAI_MAX_ITER,
            verbose=False,
        )
        verifier = CrewAIAgent(
            role="Evidence Verifier",
            goal="Remove unsupported claims and identify evidence gaps.",
            backstory="You are strict about grounding every claim in the provided evidence only.",
            llm=llm,
            allow_delegation=False,
            max_iter=CREWAI_MAX_ITER,
            verbose=False,
        )
        writer = CrewAIAgent(
            role="Research Writer",
            goal="Produce a concise final answer with clear structure and grounded conclusions.",
            backstory="You turn verified findings into a helpful response for the user.",
            llm=llm,
            allow_delegation=False,
            max_iter=CREWAI_MAX_ITER,
            verbose=False,
        )

        research_task = CrewAITask(
            description=(
                "Read the research question and the retrieved evidence.\n"
                f"Research question: {question}\n"
                f"Available sources: {available_sources}\n\n"
                "Evidence:\n"
                f"{evidence_text}\n\n"
                "Extract the most relevant supported findings and note which source labels matter."
            ),
            expected_output="A concise evidence summary with grounded findings and explicit source mentions.",
            agent=researcher,
        )
        verification_task = CrewAITask(
            description=(
                "Validate the evidence summary against the retrieved passages only.\n"
                "Delete unsupported claims, highlight uncertainty, and keep only grounded insights."
            ),
            expected_output="A verified finding set with unsupported claims removed and gaps called out.",
            agent=verifier,
            context=[research_task],
        )
        writing_task = CrewAITask(
            description=(
                "Write the final answer for the user.\n"
                "Use short sections, mention source labels where useful, and clearly state if evidence is incomplete."
            ),
            expected_output="A final grounded answer for the user.",
            agent=writer,
            context=[research_task, verification_task],
        )

        crew = CrewAICrew(
            agents=[researcher, verifier, writer],
            tasks=[research_task, verification_task, writing_task],
            process=CrewAIProcess.sequential,
            verbose=False,
            memory=False,
            tracing=False,
        )
        result = crew.kickoff()
        answer = _coerce_text_output(result)
        if answer:
            return answer
    except Exception:
        pass

    return _synthesize_research_answer(question, evidence_blocks, source_labels)


class ResearchGraphState(TypedDict, total=False):
    question: str
    source_ids: list[str]
    source_labels: list[str]
    mode: str
    max_steps: int
    subquestions: list[str]
    trace: list[dict]
    citations: list[dict]
    evidence_blocks: list[str]
    final_answer: str


def _research_plan_node(state: ResearchGraphState):
    return {
        "subquestions": _plan_research_subquestions(
            state.get("question", ""),
            state.get("source_labels", []),
            max_steps=int(state.get("max_steps") or RESEARCH_MAX_STEPS),
        )
    }


def _research_retrieve_node(state: ResearchGraphState):
    source_ids = state.get("source_ids") or []
    if not source_ids:
        return {"trace": [], "citations": [], "evidence_blocks": []}

    trace_rows = []
    aggregated_citations = []
    for subquestion in state.get("subquestions") or [state.get("question", "")]:
        _, hits = _retrieve_context_from_qdrant(subquestion, source_ids)
        step_citations = _citation_entries_from_hits(hits)
        aggregated_citations.extend(step_citations)
        trace_rows.append(
            {
                "question": subquestion,
                "retrieved_chunks": len(step_citations),
                "source_count": len({item["source_id"] for item in step_citations}),
            }
        )

    citations = _dedupe_citations(aggregated_citations)
    return {
        "trace": trace_rows,
        "citations": citations,
        "evidence_blocks": _build_evidence_blocks(citations, limit=max(6, VECTOR_SEARCH_LIMIT * 2)),
    }


def _research_route_mode(state: ResearchGraphState):
    if state.get("mode") == "crewai" and CREWAI_AVAILABLE:
        return "crew_synthesize"
    return "synthesize"


def _research_synthesize_node(state: ResearchGraphState):
    citations = state.get("citations") or []
    if not citations:
        return {
            "final_answer": "I could not retrieve enough evidence from the indexed sources for that research task."
        }
    return {
        "final_answer": _synthesize_research_answer(
            state.get("question", ""),
            state.get("evidence_blocks", []),
            state.get("source_labels", []),
        )
        or "I could not synthesize a final answer from the retrieved evidence."
    }


def _research_crewai_node(state: ResearchGraphState):
    citations = state.get("citations") or []
    if not citations:
        return {
            "final_answer": "I could not retrieve enough evidence from the indexed sources for that research task."
        }
    return {
        "final_answer": _run_crewai_deep_research(
            state.get("question", ""),
            state.get("source_labels", []),
            state.get("evidence_blocks", []),
        )
        or "I could not synthesize a final answer from the retrieved evidence."
    }


@st.cache_resource
def get_research_graph():
    if not LANGGRAPH_AVAILABLE:
        return None

    builder = StateGraph(ResearchGraphState)
    builder.add_node("plan", _research_plan_node)
    builder.add_node("retrieve", _research_retrieve_node)
    builder.add_node("synthesize", _research_synthesize_node)
    builder.add_node("crew_synthesize", _research_crewai_node)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        _research_route_mode,
        {
            "synthesize": "synthesize",
            "crew_synthesize": "crew_synthesize",
        },
    )
    builder.add_edge("synthesize", END)
    builder.add_edge("crew_synthesize", END)

    compile_kwargs = {}
    checkpointer = get_langgraph_checkpointer()
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer
    return builder.compile(**compile_kwargs)


def _run_basic_research(question, source_entries, max_steps=RESEARCH_MAX_STEPS):
    source_ids = [entry["source_id"] for entry in source_entries]
    source_labels = [entry["label"] for entry in source_entries]
    if not source_ids:
        return {
            "answer": "No indexed sources are available yet. Index a document, website, or media transcript first.",
            "citations": [],
            "trace": [],
            "subquestions": [],
        }

    subquestions = _plan_research_subquestions(question, source_labels, max_steps=max_steps)
    aggregated_hits = []
    trace_rows = []

    for subquestion in subquestions:
        _, hits = _retrieve_context_from_qdrant(subquestion, source_ids)
        citations = _citation_entries_from_hits(hits)
        aggregated_hits.extend(hits)
        trace_rows.append(
            {
                "question": subquestion,
                "retrieved_chunks": len(citations),
                "source_count": len({item["source_id"] for item in citations}),
            }
        )

    citations = _citation_entries_from_hits(aggregated_hits)
    if not citations:
        return {
            "answer": "I could not retrieve enough evidence from the indexed sources for that research task.",
            "citations": [],
            "trace": trace_rows,
            "subquestions": subquestions,
        }

    evidence_blocks = _build_evidence_blocks(citations)
    answer = _synthesize_research_answer(question, evidence_blocks, source_labels)

    return {
        "answer": answer or "I could not synthesize a final answer from the retrieved evidence.",
        "citations": citations,
        "trace": trace_rows,
        "subquestions": subquestions,
    }


def _run_agentic_research(question, source_entries, max_steps=RESEARCH_MAX_STEPS, mode="langgraph"):
    source_ids = [entry["source_id"] for entry in source_entries]
    source_labels = [entry["label"] for entry in source_entries]
    if not source_ids:
        return {
            "answer": "No indexed sources are available yet. Index a document, website, or media transcript first.",
            "citations": [],
            "trace": [],
            "subquestions": [],
        }

    graph = get_research_graph()
    if graph is None:
        return _run_basic_research(question, source_entries, max_steps=max_steps)

    thread_source = "|".join(sorted(source_ids))
    thread_seed = f"{mode}:{max_steps}:{question}:{thread_source}"
    thread_id = str(uuid.uuid5(uuid.NAMESPACE_URL, thread_seed))

    try:
        result = graph.invoke(
            {
                "question": question,
                "source_ids": source_ids,
                "source_labels": source_labels,
                "mode": mode,
                "max_steps": max_steps,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        return {
            "answer": (result.get("final_answer") or "").strip()
            or "I could not synthesize a final answer from the retrieved evidence.",
            "citations": result.get("citations", []),
            "trace": result.get("trace", []),
            "subquestions": result.get("subquestions", []),
        }
    except Exception:
        return _run_basic_research(question, source_entries, max_steps=max_steps)


def _extract_uploaded_file_text(uploaded_file):
    file_name = (uploaded_file.name or "").lower()
    if file_name.endswith(".pdf"):
        return extract_pdf_text([uploaded_file])
    if file_name.endswith(".docx"):
        return extract_word_text([uploaded_file])
    if file_name.endswith(".pptx"):
        return extract_pptx_text([uploaded_file])
    if file_name.endswith(".xlsx"):
        return extract_excel_text([uploaded_file])
    return ""


def _prepare_document_sources(uploaded_files):
    documents = []
    combined_text_parts = []
    source_ids = []
    indexing_messages = []

    for uploaded_file in uploaded_files:
        file_bytes = _read_uploaded_file_bytes(uploaded_file)
        source_hash = _hash_bytes(file_bytes)
        source_id = f"document:{source_hash}"
        source_text = _extract_uploaded_file_text(uploaded_file)
        if not source_text.strip():
            continue

        combined_text_parts.append(source_text)
        source_ids.append(source_id)
        indexing_result = _index_text_source(
            source_id=source_id,
            source_type="document",
            source_label=uploaded_file.name,
            text=source_text,
            extra_payload={
                "file_name": uploaded_file.name,
                "file_hash": source_hash,
            },
        )
        indexing_messages.append(indexing_result)
        documents.append(
            {
                "name": uploaded_file.name,
                "text": source_text,
                "source_id": source_id,
            }
        )

    return {
        "documents": documents,
        "text": "\n\n".join(combined_text_parts).strip(),
        "source_ids": source_ids,
        "indexing_messages": indexing_messages,
    }

# Function to extract audio from video and save it as a file
def extract_audio_from_video(video_file):
    try:
        video_file.seek(0)
    except Exception:
        pass
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video_file:
        tmp_video_file.write(video_file.read())
        tmp_video_file_path = tmp_video_file.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".aac") as tmp_audio_file:
        audio_file_path = tmp_audio_file.name

    video = None
    try:
        video = VideoFileClip(tmp_video_file_path)
        if video.audio is None:
            if os.path.exists(audio_file_path):
                os.remove(audio_file_path)
            return None
        video.audio.write_audiofile(audio_file_path, codec='aac')
    except OSError:
        st.error("Unable to process video audio on this system. Please ensure FFmpeg is installed and available.")
        if os.path.exists(audio_file_path):
            os.remove(audio_file_path)
        return None
    except Exception as e:
        st.error(f"Error extracting audio: {e}")
        if os.path.exists(audio_file_path):
            os.remove(audio_file_path)
        return None
    finally:
        if video is not None:
            video.close()
        if os.path.exists(tmp_video_file_path):
            os.remove(tmp_video_file_path)

    return audio_file_path


def transcribe_audio_file(audio_file_path):
    if not audio_file_path or not os.path.exists(audio_file_path):
        return ""

    try:
        whisper_model = get_whisper_model()
        segments, _ = whisper_model.transcribe(
            audio_file_path,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=True,
        )
        transcript_parts = []
        for segment in segments:
            text = (segment.text or "").strip()
            if text:
                transcript_parts.append(text)
        return " ".join(transcript_parts).strip()
    except Exception as exc:
        st.error(f"Error transcribing audio: {exc}")
        return ""


def _format_video_duration(duration_seconds):
    try:
        total_seconds = max(int(round(float(duration_seconds or 0))), 0)
    except Exception:
        total_seconds = 0
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _sample_video_frames(video_file, max_frames=4, max_dimension=640):
    try:
        video_file.seek(0)
    except Exception:
        pass

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video_file:
        tmp_video_file.write(video_file.read())
        tmp_video_file_path = tmp_video_file.name

    clip = None
    sampled_frames = []
    metadata = {}
    try:
        clip = VideoFileClip(tmp_video_file_path)
        duration = float(getattr(clip, "duration", 0) or 0)
        width, height = clip.size if getattr(clip, "size", None) else (0, 0)
        fps = float(getattr(clip, "fps", 0) or 0)
        metadata = {
            "duration_seconds": duration,
            "duration_label": _format_video_duration(duration),
            "width": int(width or 0),
            "height": int(height or 0),
            "fps": round(fps, 2) if fps else 0,
        }

        if duration <= 0:
            timestamps = [0.0]
        else:
            ratio_points = [0.1, 0.35, 0.6, 0.85][:max_frames]
            timestamps = []
            for ratio in ratio_points:
                timestamp = min(max(duration * ratio, 0.0), max(duration - 0.05, 0.0))
                timestamps.append(round(timestamp, 2))
            timestamps = sorted(dict.fromkeys(timestamps))

        for timestamp in timestamps:
            try:
                frame_array = clip.get_frame(timestamp)
                frame_image = Image.fromarray(frame_array)
                original_width, original_height = frame_image.size
                longest_edge = max(original_width, original_height, 1)
                if longest_edge > max_dimension:
                    scale = max_dimension / float(longest_edge)
                    resized_size = (
                        max(1, int(round(original_width * scale))),
                        max(1, int(round(original_height * scale))),
                    )
                    frame_image = frame_image.resize(resized_size)

                buffer = io.BytesIO()
                frame_image.save(buffer, format="JPEG", quality=85, optimize=True)
                sampled_frames.append(
                    {
                        "timestamp": timestamp,
                        "timestamp_label": _format_video_duration(timestamp),
                        "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                    }
                )
            except Exception:
                continue
    except Exception as exc:
        st.error(f"Error extracting video frames: {exc}")
    finally:
        if clip is not None:
            clip.close()
        if os.path.exists(tmp_video_file_path):
            os.remove(tmp_video_file_path)
        try:
            video_file.seek(0)
        except Exception:
            pass

    return sampled_frames, metadata


def _analyze_single_video_frame(frame_sample, metadata_lines):
    image_base64 = (frame_sample or {}).get("image_base64", "")
    timestamp_label = (frame_sample or {}).get("timestamp_label", "unknown")
    if not image_base64 or not check_ollama_status():
        return ""

    prompt = (
        "Analyze this single video frame carefully. "
        "Describe only what is clearly visible in plain English. "
        "Mention people, objects, environment, screens, charts, UI, text, tools, or notable actions if visible. "
        "Do not guess audio, intent, or hidden details. "
        "Return 2 to 4 short sentences.\n\n"
        f"Frame timestamp: {timestamp_label}\n"
        "Video metadata:\n- " + "\n- ".join(metadata_lines)
    )

    try:
        response = ollama_client.generate(
            model=_resolve_ollama_model(),
            prompt=prompt,
            images=[image_base64],
        )
        described_text = (response.get("response") or "").strip()
        if described_text:
            return described_text
    except Exception:
        pass

    try:
        response = ollama_client.chat(
            model=_resolve_ollama_model(),
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_base64],
                }
            ],
        )
        described_text = (((response or {}).get("message") or {}).get("content") or "").strip()
        if described_text:
            return described_text
    except Exception:
        pass

    return ""


def _summarize_video_frame_descriptions(frame_descriptions, metadata_lines):
    description_text = "\n".join(
        f"- {item['timestamp']}: {item['description']}"
        for item in frame_descriptions
        if item.get("description")
    ).strip()
    if not description_text:
        return ""

    prompt = (
        "You are summarizing a silent or partially silent video from frame-by-frame observations. "
        "Write a concise but useful visual summary in plain English. "
        "Mention the setting, visible actions, scene progression, on-screen text or UI, and any notable objects. "
        "Do not invent dialogue or unsupported details.\n\n"
        "Video metadata:\n- " + "\n- ".join(metadata_lines) + "\n\n"
        "Frame observations:\n" + description_text
    )

    if check_ollama_status():
        try:
            response = ollama_client.generate(model=_resolve_ollama_model(), prompt=prompt)
            summary_text = (response.get("response") or "").strip()
            if summary_text:
                return summary_text
        except Exception:
            pass

    messages = [
        {
            "role": "system",
            "content": "Summarize visual video observations clearly and conservatively. Return only the summary.",
        },
        {"role": "user", "content": prompt},
    ]
    return (_cloud_fallback_response(messages, temperature=0.1) or "").strip()


def _analyze_video_visual_content(video_file):
    frame_samples, metadata = _sample_video_frames(video_file)
    if not frame_samples:
        return "", metadata, []

    metadata_lines = [
        f"Duration: {metadata.get('duration_label', '00:00')}",
        f"Resolution: {metadata.get('width', 0)}x{metadata.get('height', 0)}",
    ]
    if metadata.get("fps"):
        metadata_lines.append(f"FPS: {metadata['fps']}")

    frame_descriptions = []
    for frame_sample in frame_samples:
        description = _analyze_single_video_frame(frame_sample, metadata_lines)
        cleaned_description = re.sub(r"\s+", " ", description).strip()
        if cleaned_description:
            frame_descriptions.append(
                {
                    "timestamp": frame_sample["timestamp_label"],
                    "description": cleaned_description,
                }
            )

    if frame_descriptions:
        summary_text = _summarize_video_frame_descriptions(frame_descriptions, metadata_lines)
        if summary_text:
            return summary_text, metadata, frame_samples

        fallback_frame_summary = "\n".join(
            f"{item['timestamp']}: {item['description']}" for item in frame_descriptions
        ).strip()
        if fallback_frame_summary:
            return fallback_frame_summary, metadata, frame_samples

    return "", metadata, frame_samples


def _prepare_media_source(video_file, audio_file_path):
    video_bytes = _read_uploaded_file_bytes(video_file)
    source_hash = _hash_bytes(video_bytes)
    source_id = f"media:{source_hash}"
    transcript = transcribe_audio_file(audio_file_path)
    visual_summary, video_metadata, frame_samples = _analyze_video_visual_content(video_file)

    context_parts = []
    transcript_source = "faster-whisper" if transcript else "none"
    if transcript:
        context_parts.append(f"Audio transcript:\n{transcript}")
    if visual_summary:
        context_parts.append(f"Visual analysis:\n{visual_summary}")

    combined_context = "\n\n".join(part for part in context_parts if part).strip()
    if not combined_context:
        return {
            "source_id": source_id,
            "transcript": "",
            "visual_summary": "",
            "audio_available": False,
            "frame_samples": frame_samples,
            "indexing_result": {
                "ok": False,
                "message": "No usable audio transcript or visual analysis could be generated from this video.",
            },
        }

    indexing_result = _index_text_source(
        source_id=source_id,
        source_type="media",
        source_label=video_file.name,
        text=combined_context,
        extra_payload={
            "file_name": video_file.name,
            "file_hash": source_hash,
            "transcript_source": transcript_source,
            "audio_available": bool(transcript),
            "has_visual_summary": bool(visual_summary),
            "video_duration": video_metadata.get("duration_label", ""),
            "video_resolution": f"{video_metadata.get('width', 0)}x{video_metadata.get('height', 0)}",
        },
    )
    status_message = (
        "Media context generated from audio transcript and visual analysis."
        if transcript and visual_summary
        else "No audio detected. Visual analysis was generated from sampled video frames."
        if visual_summary
        else "Audio transcript generated successfully."
    )
    indexing_result["message"] = status_message
    return {
        "source_id": source_id,
        "transcript": combined_context,
        "visual_summary": visual_summary,
        "audio_available": bool(transcript),
        "frame_samples": frame_samples,
        "indexing_result": indexing_result,
    }


TRANSLATION_CHUNK_LIMIT = 4500
_REPORTLAB_FONT_CACHE = {}
TRANSLATION_LANGUAGE_LABELS = {
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
}


def _split_text_for_translation(text, max_chars=TRANSLATION_CHUNK_LIMIT):
    clean_text = (text or "").strip()
    if not clean_text:
        return []

    paragraphs = re.split(r"\n{2,}", clean_text)
    chunks = []
    current_chunk = ""

    def flush_current():
        nonlocal current_chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        current_chunk = ""

    for paragraph in paragraphs:
        normalized_paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if not normalized_paragraph:
            continue

        if len(normalized_paragraph) <= max_chars:
            candidate = (
                f"{current_chunk}\n\n{normalized_paragraph}".strip()
                if current_chunk
                else normalized_paragraph
            )
            if len(candidate) <= max_chars:
                current_chunk = candidate
                continue

            flush_current()
            current_chunk = normalized_paragraph
            continue

        flush_current()
        sentences = re.split(r"(?<=[.!?])\s+", normalized_paragraph)
        sentence_buffer = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) > max_chars:
                words = sentence.split()
                word_buffer = ""
                for word in words:
                    candidate = f"{word_buffer} {word}".strip()
                    if len(candidate) <= max_chars:
                        word_buffer = candidate
                    else:
                        if word_buffer:
                            chunks.append(word_buffer.strip())
                        word_buffer = word
                if word_buffer:
                    chunks.append(word_buffer.strip())
                sentence_buffer = ""
                continue

            candidate = f"{sentence_buffer} {sentence}".strip()
            if len(candidate) <= max_chars:
                sentence_buffer = candidate
            else:
                if sentence_buffer:
                    chunks.append(sentence_buffer.strip())
                sentence_buffer = sentence
        if sentence_buffer:
            chunks.append(sentence_buffer.strip())

    flush_current()
    return chunks


def _translation_language_label(language_code):
    return TRANSLATION_LANGUAGE_LABELS.get((language_code or "").strip().lower(), (language_code or "target language").upper())


def _translate_chunk_with_google(text_chunk, dest_language, attempts=2):
    last_error = None
    for attempt_index in range(attempts):
        try:
            translator = GoogleTranslator(source="auto", target=dest_language)
            translated = translator.translate(text_chunk)
            translated = (translated or "").strip()
            if translated:
                return translated
        except Exception as exc:
            last_error = exc
            if attempt_index < attempts - 1:
                time.sleep(1)
    raise last_error if last_error else RuntimeError("Google translation failed.")


def _translate_chunk_with_llm(text_chunk, dest_language):
    target_label = _translation_language_label(dest_language)
    prompt = (
        f"Translate the following text into {target_label}. "
        "Preserve meaning, bullets, line breaks, structure, names, numbers, and technical terms where appropriate. "
        "Do not summarize. Do not explain. Return only the translated text.\n\n"
        f"Text:\n{text_chunk}"
    )

    if check_ollama_status():
        try:
            response = ollama_client.generate(model=_resolve_ollama_model(), prompt=prompt)
            translated = (response.get("response") or "").strip()
            if translated:
                return translated
        except Exception:
            pass

    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional translator. Preserve formatting, do not summarize, "
                "and return only the translated text."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    return (_cloud_fallback_response(messages, temperature=0.1) or "").strip()


def _translate_chunk(text_chunk, dest_language):
    provider_errors = []

    try:
        return _translate_chunk_with_google(text_chunk, dest_language)
    except Exception as exc:
        provider_errors.append(f"Google: {exc}")

    translated = _translate_chunk_with_llm(text_chunk, dest_language)
    if translated:
        return translated

    error_message = "; ".join(provider_errors) if provider_errors else "Translation failed."
    raise RuntimeError(error_message)


def _reportlab_font_candidates(target_language):
    language_font_map = {
        "hi": [
            ("NotoSansDevanagari", "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
            ("NotoSans", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        ],
        "bn": [
            ("NotoSansBengali", "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"),
            ("NotoSans", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        ],
        "ta": [
            ("NotoSansTamil", "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"),
            ("NotoSans", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        ],
        "te": [
            ("NotoSansTelugu", "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf"),
            ("NotoSans", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        ],
    }
    default_candidates = [
        ("NotoSans", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        ("Helvetica", ""),
    ]
    return language_font_map.get((target_language or "").strip().lower(), default_candidates) + default_candidates


def _resolve_reportlab_font(target_language):
    cache_key = (target_language or "default").strip().lower()
    if cache_key in _REPORTLAB_FONT_CACHE:
        return _REPORTLAB_FONT_CACHE[cache_key]

    for font_name, font_path in _reportlab_font_candidates(target_language):
        if font_name == "Helvetica":
            _REPORTLAB_FONT_CACHE[cache_key] = "Helvetica"
            return "Helvetica"
        if font_path and os.path.exists(font_path):
            try:
                registered_names = pdfmetrics.getRegisteredFontNames()
                if font_name not in registered_names:
                    pdfmetrics.registerFont(TTFont(font_name, font_path))
                _REPORTLAB_FONT_CACHE[cache_key] = font_name
                return font_name
            except Exception:
                continue

    _REPORTLAB_FONT_CACHE[cache_key] = "Helvetica"
    return "Helvetica"


def _wrap_pdf_text(text, font_name, font_size, max_width):
    wrapped_lines = []
    for paragraph in re.split(r"\n{2,}", (text or "").strip()):
        paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if not paragraph:
            wrapped_lines.append("")
            continue

        words = paragraph.split()
        current_line = ""
        for word in words:
            candidate = f"{current_line} {word}".strip()
            if pdfmetrics.stringWidth(candidate, font_name, font_size) <= max_width:
                current_line = candidate
            else:
                if current_line:
                    wrapped_lines.append(current_line)
                current_line = word
        if current_line:
            wrapped_lines.append(current_line)
        wrapped_lines.append("")

    while wrapped_lines and wrapped_lines[-1] == "":
        wrapped_lines.pop()
    return wrapped_lines


def create_translated_pdf_bytes(page_texts, target_language):
    output_buffer = io.BytesIO()
    pdf_canvas = canvas.Canvas(output_buffer, pagesize=A4)
    page_width, page_height = A4
    margin_x = 50
    margin_y = 52
    usable_width = page_width - (margin_x * 2)
    font_name = _resolve_reportlab_font(target_language)
    font_size = 11
    line_height = 15

    for page_index, page_text in enumerate(page_texts or [], start=1):
        lines = _wrap_pdf_text(page_text or "", font_name, font_size, usable_width)
        if not lines:
            lines = [" "]

        current_y = page_height - margin_y
        pdf_canvas.setFont(font_name, font_size)
        pdf_canvas.drawString(margin_x, current_y, f"Translated Page {page_index}")
        current_y -= line_height * 1.5

        for line in lines:
            if current_y <= margin_y:
                pdf_canvas.showPage()
                pdf_canvas.setFont(font_name, font_size)
                current_y = page_height - margin_y
            pdf_canvas.drawString(margin_x, current_y, line if line else " ")
            current_y -= line_height

        pdf_canvas.showPage()

    pdf_canvas.save()
    output_buffer.seek(0)
    return output_buffer.getvalue()


def _pdf_overlay_font_details(target_language, prefer_bold=True):
    language_font_map = {
        "hi": [
            ("NotoSansDevanagariBold", "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"),
            ("NotoSansDevanagari", "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
        ],
        "bn": [
            ("NotoSansBengaliBold", "/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf"),
            ("NotoSansBengali", "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"),
        ],
        "ta": [
            ("NotoSansTamilBold", "/usr/share/fonts/truetype/noto/NotoSansTamil-Bold.ttf"),
            ("NotoSansTamil", "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"),
        ],
        "te": [
            ("NotoSansTeluguBold", "/usr/share/fonts/truetype/noto/NotoSansTelugu-Bold.ttf"),
            ("NotoSansTelugu", "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf"),
        ],
    }
    latin_candidates = [
        ("NotoSansBold", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
        ("NotoSans", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
    ]
    candidates = language_font_map.get((target_language or "").strip().lower(), []) + latin_candidates
    if not prefer_bold:
        candidates = candidates[::-1]
    for font_name, font_path in candidates:
        if font_path and os.path.exists(font_path):
            safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", font_name).strip("_") or "OverlayFont"
            return safe_name, font_path
    return "helv", ""


def _extract_pdf_translation_blocks(page):
    if fitz is None:
        return []

    blocks = []
    try:
        page_dict = page.get_text("dict")
    except Exception:
        return []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue

        line_texts = []
        span_sizes = []
        span_fonts = []
        block_lines = []
        for line in block.get("lines", []):
            span_texts = []
            line_span_sizes = []
            line_span_fonts = []
            for span in line.get("spans", []):
                span_text = (span.get("text") or "").rstrip()
                if span_text:
                    span_texts.append(span_text)
                    span_sizes.append(float(span.get("size") or 0))
                    span_fonts.append((span.get("font") or "").strip())
                    line_span_sizes.append(float(span.get("size") or 0))
                    line_span_fonts.append((span.get("font") or "").strip())
            if span_texts:
                joined_line_text = "".join(span_texts).strip()
                line_texts.append(joined_line_text)
                block_lines.append(
                    {
                        "text": joined_line_text,
                        "bbox": line.get("bbox") or bbox,
                        "font_size": max(line_span_sizes) if line_span_sizes else 10.0,
                        "font_name": line_span_fonts[0] if line_span_fonts else "helv",
                    }
                )

        block_text = "\n".join(line for line in line_texts if line).strip()
        normalized_text = re.sub(r"\s+", " ", block_text).strip()
        if len(normalized_text) < 2:
            continue

        bbox = block.get("bbox") or (0, 0, 0, 0)
        font_size = max(span_sizes) if span_sizes else 10.0
        font_name = span_fonts[0] if span_fonts else "helv"
        blocks.append(
            {
                "rect": bbox,
                "text": block_text,
                "font_size": font_size,
                "font_name": font_name,
                "lines": block_lines,
            }
        )

    return blocks


def _estimate_pdf_block_font_size(original_text, translated_text, original_font_size):
    base_size = max(float(original_font_size or 10.0), 6.0)
    original_length = max(len((original_text or "").strip()), 1)
    translated_length = max(len((translated_text or "").strip()), 1)
    expansion_ratio = translated_length / original_length

    if expansion_ratio <= 1.05:
        return base_size
    if expansion_ratio <= 1.2:
        return max(base_size * 0.94, 6.0)
    if expansion_ratio <= 1.4:
        return max(base_size * 0.88, 6.0)
    if expansion_ratio <= 1.7:
        return max(base_size * 0.80, 5.5)
    return max(base_size * 0.72, 5.0)


def _split_translated_text_for_pdf_lines(translated_text, line_specs):
    line_count = max(len(line_specs or []), 1)
    clean_text = re.sub(r"\s+", " ", (translated_text or "").strip())
    if not clean_text:
        return [""] * line_count

    if line_count == 1:
        return [clean_text]

    words = clean_text.split()
    if not words:
        return [clean_text] + ([""] * (line_count - 1))

    target_lengths = []
    original_lengths = [max(len(re.sub(r"\s+", "", spec.get("text", ""))), 1) for spec in (line_specs or [])]
    total_original_length = max(sum(original_lengths), 1)
    total_translated_length = max(len(clean_text.replace(" ", "")), 1)
    for original_length in original_lengths:
        target_lengths.append(max(int(round(total_translated_length * (original_length / total_original_length))), 1))

    output_lines = []
    current_words = []
    current_index = 0

    for line_index in range(line_count):
        if line_index == line_count - 1:
            remaining = " ".join(words[current_index:]).strip()
            output_lines.append(remaining)
            break

        target_length = target_lengths[line_index] if line_index < len(target_lengths) else target_lengths[-1]
        collected_length = 0
        current_words = []
        while current_index < len(words):
            next_word = words[current_index]
            proposed = (" ".join(current_words + [next_word])).strip()
            proposed_length = len(proposed.replace(" ", ""))
            if current_words and proposed_length > target_length and (len(words) - current_index) >= (line_count - line_index - 1):
                break
            current_words.append(next_word)
            collected_length = proposed_length
            current_index += 1
            if collected_length >= target_length and current_words:
                break
        output_lines.append(" ".join(current_words).strip())

    if len(output_lines) < line_count:
        output_lines.extend([""] * (line_count - len(output_lines)))
    return output_lines[:line_count]


def create_translated_pdf_bytes_preserving_layout(uploaded_file, target_language):
    if fitz is None:
        page_texts = extract_pdf_page_texts(uploaded_file)
        translated_pages = [translate_text(page_text, target_language) if page_text.strip() else "" for page_text in page_texts]
        return create_translated_pdf_bytes(translated_pages, target_language), "\n\n".join(
            page for page in translated_pages if page
        ).strip()

    uploaded_file.seek(0)
    pdf_bytes = uploaded_file.read()
    uploaded_file.seek(0)
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    preview_fragments = []
    overlay_font_name, overlay_font_path = _pdf_overlay_font_details(target_language)

    try:
        for page in document:
            if overlay_font_path:
                try:
                    page.insert_font(fontname=overlay_font_name, fontfile=overlay_font_path)
                except Exception:
                    pass

            for block in _extract_pdf_translation_blocks(page):
                original_text = (block.get("text") or "").strip()
                if not original_text:
                    continue

                translated_text = translate_text(original_text, target_language)
                if not translated_text:
                    continue
                preview_fragments.append(translated_text)
                line_specs = block.get("lines") or []
                translated_lines = _split_translated_text_for_pdf_lines(translated_text, line_specs)
                font_name = overlay_font_name if overlay_font_path else "helv"

                if not line_specs:
                    line_specs = [
                        {
                            "text": original_text,
                            "bbox": block["rect"],
                            "font_size": block.get("font_size", 10.0),
                            "font_name": block.get("font_name", "helv"),
                        }
                    ]
                    translated_lines = [translated_text]

                for line_spec, translated_line in zip(line_specs, translated_lines):
                    line_text = (translated_line or "").strip()
                    if not line_text:
                        continue
                    rect = fitz.Rect(line_spec["bbox"])
                    rect.x0 = max(rect.x0 - 1.0, 0)
                    rect.y0 = max(rect.y0 - 0.8, 0)
                    rect.x1 = min(rect.x1 + 1.0, page.rect.width)
                    rect.y1 = min(rect.y1 + 0.8, page.rect.height)

                    target_font_size = _estimate_pdf_block_font_size(
                        line_spec.get("text", ""),
                        line_text,
                        line_spec.get("font_size", block.get("font_size", 10.0)),
                    )

                    for shrink_step in range(8):
                        page.draw_rect(rect, color=None, fill=(1, 1, 1), overlay=True)
                        render_size = max(target_font_size - (shrink_step * 0.35), 4.6)
                        insert_kwargs = {
                            "fontsize": render_size,
                            "fontname": font_name,
                            "color": (0, 0, 0),
                            "align": 0,
                            "overlay": True,
                            "lineheight": 1.0,
                        }
                        if overlay_font_path:
                            insert_kwargs["fontfile"] = overlay_font_path
                        result = page.insert_textbox(rect, line_text, **insert_kwargs)
                        if result >= -1:
                            break

        translated_bytes = document.tobytes(garbage=3, deflate=True)
    finally:
        document.close()
        uploaded_file.seek(0)

    return translated_bytes, "\n\n".join(preview_fragments).strip()


def _split_text_across_runs(text, run_count, original_run_texts):
    if run_count <= 0:
        return []
    if run_count == 1:
        return [text]

    clean_text = text or ""
    if not clean_text:
        return [""] * run_count

    weights = []
    for original_text in original_run_texts or []:
        stripped = re.sub(r"\s+", "", original_text or "")
        weights.append(max(len(stripped), 1))
    if len(weights) < run_count:
        weights.extend([1] * (run_count - len(weights)))

    total_weight = max(sum(weights[:run_count]), 1)
    parts = []
    start_index = 0

    for index in range(run_count):
        if index == run_count - 1:
            parts.append(clean_text[start_index:])
            break

        remaining_text = clean_text[start_index:]
        if not remaining_text:
            parts.append("")
            continue

        proportional_end = start_index + int(round(len(clean_text) * (sum(weights[: index + 1]) / total_weight)))
        proportional_end = max(proportional_end, start_index + 1)
        proportional_end = min(proportional_end, len(clean_text) - (run_count - index - 1))

        split_index = proportional_end
        while split_index < len(clean_text) and split_index > start_index and clean_text[split_index - 1] not in {" ", "\n", "\t", "-", ",", ".", ";", ":"}:
            split_index -= 1
            if split_index <= start_index + 1:
                split_index = proportional_end
                break

        parts.append(clean_text[start_index:split_index])
        start_index = split_index

    if len(parts) < run_count:
        parts.extend([""] * (run_count - len(parts)))
    return parts[:run_count]


def _replace_docx_paragraph_text_preserving_runs(paragraph, translated_text):
    runs = list(paragraph.runs)
    if not runs:
        paragraph.add_run(translated_text)
        return

    run_texts = [run.text or "" for run in runs]
    distributed_text = _split_text_across_runs(translated_text, len(runs), run_texts)
    for run, chunk_text in zip(runs, distributed_text):
        run.text = chunk_text


def _replace_pptx_paragraph_text_preserving_runs(paragraph, translated_text):
    runs = list(paragraph.runs)
    if not runs:
        paragraph.text = translated_text
        return

    run_texts = [run.text or "" for run in runs]
    distributed_text = _split_text_across_runs(translated_text, len(runs), run_texts)
    for run, chunk_text in zip(runs, distributed_text):
        run.text = chunk_text


def _iter_docx_paragraphs(container):
    for paragraph in getattr(container, "paragraphs", []):
        yield paragraph
    for table in getattr(container, "tables", []):
        for row in table.rows:
            for cell in row.cells:
                yield from _iter_docx_paragraphs(cell)


def create_translated_docx_bytes(uploaded_file, target_language):
    uploaded_file.seek(0)
    doc = Document(uploaded_file)
    preview_fragments = []

    for para in _iter_docx_paragraphs(doc):
        original_text = (para.text or "").strip()
        if original_text:
            translated_text = translate_text(original_text, target_language)
            _replace_docx_paragraph_text_preserving_runs(para, translated_text)
            if translated_text:
                preview_fragments.append(translated_text)

    output_buffer = io.BytesIO()
    doc.save(output_buffer)
    uploaded_file.seek(0)
    output_buffer.seek(0)
    return output_buffer.getvalue(), "\n\n".join(preview_fragments).strip()


def create_translated_pptx_bytes(uploaded_file, target_language):
    uploaded_file.seek(0)
    presentation = pptx.Presentation(uploaded_file)
    preview_fragments = []

    for slide in presentation.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text_frame") and shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    original_text = "".join(run.text for run in paragraph.runs).strip()
                    if not original_text:
                        continue
                    translated_text = translate_text(original_text, target_language)
                    if translated_text:
                        preview_fragments.append(translated_text)
                    _replace_pptx_paragraph_text_preserving_runs(paragraph, translated_text)

    output_buffer = io.BytesIO()
    presentation.save(output_buffer)
    uploaded_file.seek(0)
    output_buffer.seek(0)
    return output_buffer.getvalue(), "\n\n".join(preview_fragments).strip()


def create_translated_xlsx_bytes(uploaded_file, target_language):
    uploaded_file.seek(0)
    workbook = load_workbook(uploaded_file)
    preview_fragments = []

    for sheet in workbook.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.strip():
                    translated_text = translate_text(cell.value.strip(), target_language)
                    cell.value = translated_text
                    if translated_text:
                        preview_fragments.append(translated_text)

    output_buffer = io.BytesIO()
    workbook.save(output_buffer)
    uploaded_file.seek(0)
    output_buffer.seek(0)
    return output_buffer.getvalue(), "\n\n".join(preview_fragments).strip()


def create_translated_txt_bytes(uploaded_file, target_language):
    source_text = extract_txt_content(uploaded_file)
    translated_text = translate_text(source_text, target_language)
    return translated_text.encode("utf-8"), translated_text


def translate_uploaded_file(uploaded_file, target_language):
    file_extension = os.path.splitext(uploaded_file.name or "")[1].lower()
    output_stem = os.path.splitext(uploaded_file.name or "translated_document")[0]

    if file_extension == ".pdf":
        translated_bytes, preview_text = create_translated_pdf_bytes_preserving_layout(uploaded_file, target_language)
        return {
            "bytes": translated_bytes,
            "filename": f"{output_stem}_{target_language}.pdf",
            "mime": "application/pdf",
            "preview": preview_text,
        }

    if file_extension == ".docx":
        translated_bytes, preview_text = create_translated_docx_bytes(uploaded_file, target_language)
        return {
            "bytes": translated_bytes,
            "filename": f"{output_stem}_{target_language}.docx",
            "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "preview": preview_text,
        }

    if file_extension == ".pptx":
        translated_bytes, preview_text = create_translated_pptx_bytes(uploaded_file, target_language)
        return {
            "bytes": translated_bytes,
            "filename": f"{output_stem}_{target_language}.pptx",
            "mime": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "preview": preview_text,
        }

    if file_extension == ".xlsx":
        translated_bytes, preview_text = create_translated_xlsx_bytes(uploaded_file, target_language)
        return {
            "bytes": translated_bytes,
            "filename": f"{output_stem}_{target_language}.xlsx",
            "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "preview": preview_text,
        }

    if file_extension == ".txt":
        translated_bytes, preview_text = create_translated_txt_bytes(uploaded_file, target_language)
        return {
            "bytes": translated_bytes,
            "filename": f"{output_stem}_{target_language}.txt",
            "mime": "text/plain",
            "preview": preview_text,
        }

    raise ValueError("Unsupported file type. Please upload a PDF, DOCX, PPTX, XLSX, or TXT file.")


# Function to translate text to a target language
def translate_text(text, dest_language):
    clean_text = (text or "").strip()
    if not clean_text:
        return ""

    try:
        chunks = _split_text_for_translation(clean_text)
        translated_chunks = []
        for chunk in chunks:
            translated_chunk = _translate_chunk(chunk, dest_language)
            translated_chunks.append((translated_chunk or "").strip())
        return "\n\n".join(chunk for chunk in translated_chunks if chunk).strip()
    except Exception as e:
        st.error(f"Error translating text: {e}. Google Translate may be busy, and fallback providers may also be unavailable right now.")
        return ""


# Function to convert natural language to SQL using local Ollama or Groq
def text_to_sql(query):
    prompt = (
        "Convert the following natural language query into an SQL statement. "
        "Return only SQL without markdown fences.\n\n"
        f"Query: {query}\nSQL:"
    )
    messages = [
        {"role": "system", "content": "You convert natural language to valid SQL. Return SQL only."},
        {"role": "user", "content": query},
    ]
    
    if check_ollama_status():
        try:
            response = ollama_client.generate(model=_resolve_ollama_model(), prompt=prompt)
            sql_query = response.get("response", "")
            return sql_query.replace("```sql", "").replace("```", "").strip()
        except Exception:
            pass

    sql_query = _cloud_fallback_response(messages, temperature=0.1)
    if sql_query:
        return sql_query.replace("```sql", "").replace("```", "").strip()

    return "Unable to generate SQL right now. Please try again."


def _sentence_similarity_score(left, right):
    left_tokens = set(re.findall(r"[a-z0-9]+", (left or "").lower()))
    right_tokens = set(re.findall(r"[a-z0-9]+", (right or "").lower()))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)


def _remove_repetitive_sentences(text):
    raw_text = (text or "").strip()
    if not raw_text:
        return ""

    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", raw_text)
    kept_parts = []
    for part in parts:
        candidate = re.sub(r"\s+", " ", part).strip()
        if not candidate:
            continue

        candidate_key = re.sub(r"[^a-z0-9 ]+", "", candidate.lower()).strip()
        is_repetitive = False
        for kept in kept_parts:
            kept_key = re.sub(r"[^a-z0-9 ]+", "", kept.lower()).strip()
            if candidate_key == kept_key:
                is_repetitive = True
                break
            if candidate_key and kept_key and (
                candidate_key in kept_key or kept_key in candidate_key
            ):
                if min(len(candidate_key), len(kept_key)) > 40:
                    is_repetitive = True
                    break
            if _sentence_similarity_score(candidate, kept) >= 0.72:
                is_repetitive = True
                break

        if not is_repetitive:
            kept_parts.append(candidate)

    cleaned = " ".join(kept_parts)
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def _normalize_markdown_response(text):
    formatted = (text or "").replace("\r\n", "\n").strip()
    formatted = re.sub(r'^\s{0,3}#{1,6}\s*(.+?)\s*$', r'**\1**', formatted, flags=re.M)
    formatted = re.sub(r'(?<!\n)(\d+\.\s)', r'\n\1', formatted)
    formatted = re.sub(r'(?<!\n)([-*]\s)', r'\n\1', formatted)
    formatted = re.sub(r'\n{3,}', '\n\n', formatted)
    formatted = _remove_repetitive_sentences(formatted)
    return formatted.strip()


def _speech_ready_text(text):
    spoken = (text or "").strip()
    spoken = re.sub(r'\bSARVABODH\.AI\b', BRAND_SPOKEN_NAME, spoken, flags=re.I)
    spoken = re.sub(r'\bSARVABODH AI\b', BRAND_SPOKEN_NAME, spoken, flags=re.I)
    spoken = re.sub(r'```.*?```', ' ', spoken, flags=re.S)
    spoken = re.sub(r'`([^`]*)`', r'\1', spoken)
    spoken = re.sub(r'^\s{0,3}#{1,6}\s*', '', spoken, flags=re.M)
    spoken = re.sub(r'^\s*[-*]\s+', ' ', spoken, flags=re.M)
    spoken = re.sub(r'^\s*\d+\.\s+', ' ', spoken, flags=re.M)
    spoken = spoken.replace("**", "").replace("*", "")
    spoken = spoken.replace("_", " ")
    spoken = re.sub(r'\[(.*?)\]\((.*?)\)', r'\1', spoken)
    spoken = re.sub(r'\n{2,}', '. ', spoken)
    spoken = re.sub(r'\n+', ', ', spoken)
    spoken = re.sub(r'\s+', ' ', spoken).strip()
    spoken = re.sub(r'\.\s*\.', '.', spoken)
    return spoken


def _detect_speech_language(text, user_prompt=""):
    sample = f"{user_prompt or ''} {text or ''}".strip()
    checks = [
        ("hi-IN", r"[\u0900-\u097F]"),
        ("bn-IN", r"[\u0980-\u09FF]"),
        ("gu-IN", r"[\u0A80-\u0AFF]"),
        ("pa-IN", r"[\u0A00-\u0A7F]"),
        ("ta-IN", r"[\u0B80-\u0BFF]"),
        ("te-IN", r"[\u0C00-\u0C7F]"),
        ("kn-IN", r"[\u0C80-\u0CFF]"),
        ("ml-IN", r"[\u0D00-\u0D7F]"),
        ("ur-PK", r"[\u0600-\u06FF]"),
    ]
    for lang_code, pattern in checks:
        if re.search(pattern, sample):
            return lang_code

    lowered = sample.lower()
    if sum(1 for token in HINGLISH_MARKERS if re.search(rf"\b{re.escape(token)}\b", lowered)) >= 2:
        return "en-IN"

    return "en-IN"


def _generate_tts_audio_base64(text, lang_code):
    config = TTS_LANGUAGE_SETTINGS.get(lang_code, TTS_LANGUAGE_SETTINGS["en-IN"])
    try:
        buffer = io.BytesIO()
        tts = gTTS(text=text, lang=config["gtts_lang"], tld=config["tld"], slow=False)
        tts.write_to_fp(buffer)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return ""


def _pcm_to_wav_base64(raw_pcm_base64, sample_rate=24000):
    try:
        pcm_bytes = base64.b64decode(raw_pcm_base64)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm_bytes)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return ""


def _elevenlabs_headers():
    if not ELEVENLABS_API_KEY:
        return {}
    return {"xi-api-key": ELEVENLABS_API_KEY}


def _looks_hinglish(text):
    sample = (text or "").strip()
    if not sample:
        return False
    if re.search(r"[\u0900-\u097F]", sample):
        return True
    lowered = sample.lower()
    return sum(1 for token in HINGLISH_MARKERS if re.search(rf"\b{re.escape(token)}\b", lowered)) >= 2


def _normalize_hinglish_for_speech(text):
    normalized = (text or "").strip()
    if not normalized or not _looks_hinglish(normalized):
        return normalized

    for source, target in HINGLISH_SPEECH_REPLACEMENTS:
        normalized = re.sub(rf"(?i)\b{re.escape(source)}\b", target, normalized)

    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _prepare_tts_text(text, user_prompt=""):
    spoken = _speech_ready_text(text)
    combined_sample = f"{user_prompt or ''} {spoken}".strip()
    if _looks_hinglish(combined_sample):
        return _normalize_hinglish_for_speech(spoken)
    return spoken


def _preferred_spoken_lang_code(detected_lang, is_hinglish=False):
    if is_hinglish:
        return "hi-IN"
    return detected_lang or "en-IN"


def _elevenlabs_language_code(lang_code, text):
    if _looks_hinglish(text):
        return None
    mapping = {
        "hi-IN": "hi",
        "bn-IN": "bn",
        "gu-IN": "gu",
        "kn-IN": "kn",
        "ml-IN": "ml",
        "mr-IN": "mr",
        "pa-IN": "pa",
        "ta-IN": "ta",
        "te-IN": "te",
        "ur-PK": "ur",
    }
    return mapping.get(lang_code)


def _score_elevenlabs_voice(voice):
    labels = voice.get("labels") or {}
    sharing = voice.get("sharing") or {}
    sharing_labels = sharing.get("labels") or {}
    combined = " ".join(
        [
            str(voice.get("name") or ""),
            str(voice.get("description") or ""),
            str(labels.get("gender") or sharing_labels.get("gender") or ""),
            str(labels.get("accent") or sharing_labels.get("accent") or ""),
            str(labels.get("description") or sharing_labels.get("description") or ""),
            str(labels.get("use_case") or sharing_labels.get("use_case") or ""),
        ]
    ).lower()

    score = 0
    gender = (labels.get("gender") or sharing_labels.get("gender") or "").lower()
    if "male" in gender:
        score += 60
    if "female" in gender:
        score -= 20

    for verified in voice.get("verified_languages") or []:
        language = (verified.get("language") or "").lower()
        model_id = (verified.get("model_id") or "").lower()
        if language == "hi":
            score += 12
        if language == "en":
            score += 8
        if "multilingual" in model_id:
            score += 10

    desirable_terms = (
        "professional", "narration", "conversational", "expressive", "warm",
        "calm", "clear", "deep", "grounded", "natural"
    )
    for term in desirable_terms:
        if term in combined:
            score += 4

    if "indian" in combined:
        score += 10

    return score


def _resolve_elevenlabs_voice_id():
    cached_voice_id = _ELEVENLABS_VOICE_CACHE.get("voice_id")
    if cached_voice_id:
        return cached_voice_id

    if ELEVENLABS_VOICE_ID:
        _ELEVENLABS_VOICE_CACHE["voice_id"] = ELEVENLABS_VOICE_ID
        return ELEVENLABS_VOICE_ID

    headers = _elevenlabs_headers()
    if not headers:
        return ""

    try:
        response = requests.get(
            f"{ELEVENLABS_BASE_URL}/v2/voices",
            headers=headers,
            timeout=12,
        )
        if response.status_code >= 400:
            return ""
        voices = (response.json() or {}).get("voices") or []
        if not voices:
            return ""
        selected = max(voices, key=_score_elevenlabs_voice)
        voice_id = selected.get("voice_id", "")
        if voice_id:
            _ELEVENLABS_VOICE_CACHE["voice_id"] = voice_id
        return voice_id
    except Exception:
        return ""


def _generate_elevenlabs_tts_audio_base64(text, lang_code):
    headers = _elevenlabs_headers()
    if not headers:
        return ""

    voice_id = _resolve_elevenlabs_voice_id()
    if not voice_id:
        return ""

    request_body = {
        "text": text,
        "model_id": ELEVENLABS_TTS_MODEL,
        "previous_text": BRAND_PRONUNCIATION_GUIDE,
        "voice_settings": {
            "stability": 0.38,
            "similarity_boost": 0.82,
            "style": 0.28,
            "use_speaker_boost": True,
            "speed": 0.96,
        },
    }
    language_code = _elevenlabs_language_code(lang_code, text)
    if language_code:
        request_body["language_code"] = language_code

    try:
        response = requests.post(
            f"{ELEVENLABS_BASE_URL}/v1/text-to-speech/{voice_id}",
            params={"output_format": ELEVENLABS_OUTPUT_FORMAT},
            headers={
                **headers,
                "Content-Type": "application/json",
            },
            json=request_body,
            timeout=45,
        )
        if response.status_code >= 400:
            return ""
        return base64.b64encode(response.content).decode("ascii")
    except Exception:
        return ""


def _generate_gemini_tts_audio_base64(text, lang_code):
    if not GEMINI_API_KEY:
        return ""

    is_hinglish = _looks_hinglish(text)
    language_labels = {
        "en-IN": "English",
        "hi-IN": "Hindi",
        "bn-IN": "Bengali",
        "gu-IN": "Gujarati",
        "kn-IN": "Kannada",
        "ml-IN": "Malayalam",
        "mr-IN": "Marathi",
        "pa-IN": "Punjabi",
        "ta-IN": "Tamil",
        "te-IN": "Telugu",
        "ur-PK": "Urdu",
    }
    language_label = "Hinglish" if is_hinglish else language_labels.get(lang_code, "English")
    if is_hinglish:
        prompt_text = (
            "Read the following in fluent natural Indian Hinglish. "
            "Use a calm, natural, professional male voice. "
            "Pronounce Hindi words with natural Hindi pronunciation and English words with clear Indian English pronunciation. "
            "Do not translate, do not spell out words, and do not make Hindi words sound overly English. "
            f"{BRAND_PRONUNCIATION_GUIDE} "
            "Keep the delivery smooth, conversational, warm, and human.\n\n"
            f"Transcript: {text}"
        )
    else:
        prompt_text = (
            f"Read the following in {language_label}. "
            f"Use a calm, natural, professional male voice with clear pronunciation. "
            f"{BRAND_PRONUNCIATION_GUIDE} "
            f"Speak only the transcript and do not add extra words.\n\n"
            f"Transcript: {text}"
        )
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": GEMINI_TTS_VOICE
                    }
                }
            },
        },
    }
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_TTS_MODEL}:generateContent",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_API_KEY,
            },
            json=payload,
            timeout=90,
        )
        if response.status_code >= 400:
            return ""
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        for part in parts:
            inline_data = part.get("inlineData") or {}
            mime_type = inline_data.get("mimeType", "")
            audio_data = inline_data.get("data", "")
            if audio_data and "audio" in mime_type:
                if "L16" in mime_type or "pcm" in mime_type.lower():
                    return _pcm_to_wav_base64(audio_data)
                return audio_data
        return ""
    except Exception:
        return ""


def queue_ai_speech(text, user_prompt=""):
    tts_text = _prepare_tts_text(text, user_prompt=user_prompt)
    detected_lang = _detect_speech_language(tts_text, user_prompt=user_prompt)
    is_hinglish = _looks_hinglish(f"{user_prompt or ''} {tts_text}".strip())
    spoken_lang_code = _preferred_spoken_lang_code(detected_lang, is_hinglish=is_hinglish)
    st.session_state["pending_ai_speech"] = tts_text
    st.session_state["pending_ai_speech_lang"] = spoken_lang_code
    # For Hinglish, prefer Gemini first because it handles mixed Hindi-English delivery more naturally.
    gemini_audio = _generate_gemini_tts_audio_base64(tts_text, detected_lang)
    if gemini_audio:
        st.session_state["pending_ai_speech_audio"] = gemini_audio
        return

    # For non-Hinglish responses, prefer ElevenLabs for the most natural male voice.
    if not is_hinglish:
        elevenlabs_audio = _generate_elevenlabs_tts_audio_base64(tts_text, detected_lang)
        if elevenlabs_audio:
            st.session_state["pending_ai_speech_audio"] = elevenlabs_audio
            return

    # For Hinglish, ElevenLabs stays as the next fallback after Gemini.
    if is_hinglish:
        elevenlabs_audio = _generate_elevenlabs_tts_audio_base64(tts_text, detected_lang)
        if elevenlabs_audio:
            st.session_state["pending_ai_speech_audio"] = elevenlabs_audio
            return

    if is_hinglish:
        # Let browser/system Indian voices handle Hinglish when premium TTS providers are unavailable.
        st.session_state["pending_ai_speech_audio"] = ""
        return

    st.session_state["pending_ai_speech_audio"] = _generate_tts_audio_base64(tts_text, detected_lang)


def _render_streaming_ai_speech(
    text="",
    user_prompt="",
    final=False,
    force_stop=False,
    placeholder=None,
):
    target = placeholder or st.empty()
    if force_stop or not st.session_state.get("ai_voice_enabled", True):
        with target:
            components.html(
                """
                <script>
                const parentWin = window.parent;
                const synth = parentWin.speechSynthesis || window.speechSynthesis;
                const state = parentWin.__sarvabodhVoiceState || (parentWin.__sarvabodhVoiceState = {});
                if (synth) {
                    synth.cancel();
                }
                state.lastText = "";
                state.spokenUntil = 0;
                state.queue = [];
                state.speaking = false;
                </script>
                """,
                height=0,
            )
        return target

    spoken_text = _speech_ready_text(text)
    if not spoken_text:
        return target

    detected_lang = _detect_speech_language(spoken_text, user_prompt=user_prompt)
    is_hinglish = _looks_hinglish(f"{user_prompt or ''} {spoken_text}".strip())
    spoken_lang_code = _preferred_spoken_lang_code(detected_lang, is_hinglish=is_hinglish)
    payload = json.dumps(
        {
            "text": spoken_text,
            "lang": spoken_lang_code,
            "final": bool(final),
        }
    )
    with target:
        components.html(
            f"""
            <script>
            (() => {{
                const parentWin = window.parent;
                const synth = parentWin.speechSynthesis || window.speechSynthesis;
                if (!synth) {{
                    return;
                }}

                const payload = {payload};
                const state = parentWin.__sarvabodhVoiceState || (parentWin.__sarvabodhVoiceState = {{
                    lastText: "",
                    spokenUntil: 0,
                    queue: [],
                    speaking: false,
                    lang: "en-IN"
                }});

                const hardReset = () => {{
                    synth.cancel();
                    state.lastText = "";
                    state.spokenUntil = 0;
                    state.queue = [];
                    state.speaking = false;
                }};

                const normalizeSegment = (value) => (value || "").replace(/\\s+/g, " ").trim();

                const pickVoice = (langCode) => {{
                    const voices = synth.getVoices ? synth.getVoices() : [];
                    if (!voices || !voices.length) {{
                        return null;
                    }}
                    const prefix = (langCode || "en-IN").split("-")[0].toLowerCase();
                    const exact = voices.find((voice) => (voice.lang || "").toLowerCase() === (langCode || "").toLowerCase());
                    if (exact) {{
                        return exact;
                    }}
                    const localPreferred = voices.find((voice) => {{
                        const voiceLang = (voice.lang || "").toLowerCase();
                        return voiceLang.startsWith(prefix) && voice.localService;
                    }});
                    if (localPreferred) {{
                        return localPreferred;
                    }}
                    return voices.find((voice) => (voice.lang || "").toLowerCase().startsWith(prefix)) || voices[0];
                }};

                const speakNext = () => {{
                    if (state.speaking || !state.queue.length) {{
                        return;
                    }}
                    const nextText = normalizeSegment(state.queue.shift());
                    if (!nextText) {{
                        speakNext();
                        return;
                    }}
                    state.speaking = true;
                    const utterance = new SpeechSynthesisUtterance(nextText);
                    utterance.lang = state.lang || "en-IN";
                    const isHinglish = utterance.lang === "hi-IN" && /[A-Za-z]/.test(nextText);
                    utterance.rate = utterance.lang === "en-IN" ? 0.96 : (isHinglish ? 0.94 : 0.92);
                    utterance.pitch = isHinglish ? 0.96 : 0.94;
                    utterance.volume = 1;

                    let hasStarted = false;
                    const applyVoice = () => {{
                        if (hasStarted) {{
                            return;
                        }}
                        hasStarted = true;
                        const selectedVoice = pickVoice(utterance.lang);
                        if (selectedVoice) {{
                            utterance.voice = selectedVoice;
                            utterance.lang = selectedVoice.lang || utterance.lang;
                        }}
                        synth.speak(utterance);
                    }};

                    utterance.onend = () => {{
                        state.speaking = false;
                        speakNext();
                    }};
                    utterance.onerror = () => {{
                        state.speaking = false;
                        speakNext();
                    }};

                    if (synth.getVoices && synth.getVoices().length) {{
                        applyVoice();
                    }} else {{
                        synth.onvoiceschanged = () => applyVoice();
                        setTimeout(applyVoice, 150);
                    }}
                }};

                const findBoundary = (textValue, isFinalChunk) => {{
                    if (!textValue) {{
                        return -1;
                    }}
                    if (isFinalChunk) {{
                        return textValue.length;
                    }}

                    const sentenceRegex = /[.!?](?=\\s|$)/g;
                    let match;
                    let lastBoundary = -1;
                    while ((match = sentenceRegex.exec(textValue)) !== null) {{
                        lastBoundary = match.index + 1;
                    }}
                    if (lastBoundary > 0) {{
                        return lastBoundary;
                    }}

                    if (textValue.length > 140) {{
                        const commaBoundary = textValue.lastIndexOf(", ");
                        if (commaBoundary > 60) {{
                            return commaBoundary + 1;
                        }}
                        const spaceBoundary = textValue.lastIndexOf(" ");
                        if (spaceBoundary > 80) {{
                            return spaceBoundary;
                        }}
                    }}
                    return -1;
                }};

                const currentText = payload.text || "";
                if (!currentText) {{
                    return;
                }}

                if (state.lastText && !currentText.startsWith(state.lastText)) {{
                    hardReset();
                }}

                state.lastText = currentText;
                state.lang = payload.lang || state.lang || "en-IN";

                let remaining = currentText.slice(state.spokenUntil);
                while (remaining) {{
                    const boundary = findBoundary(remaining, payload.final);
                    if (boundary <= 0) {{
                        break;
                    }}
                    const rawSegment = remaining.slice(0, boundary);
                    state.spokenUntil += rawSegment.length;
                    const cleanedSegment = normalizeSegment(rawSegment);
                    if (cleanedSegment) {{
                        state.queue.push(cleanedSegment);
                    }}
                    remaining = currentText.slice(state.spokenUntil);
                    if (!payload.final) {{
                        const nextBoundary = findBoundary(remaining, false);
                        if (nextBoundary <= 0) {{
                            break;
                        }}
                    }}
                }}

                speakNext();
            }})();
            </script>
            """,
            height=0,
        )
    return target


def render_ai_speech():
    if not st.session_state.get("ai_voice_enabled", True):
        components.html(
            """
            <script>
            const synth = window.parent.speechSynthesis || window.speechSynthesis;
            if (synth) {
                synth.cancel();
            }
            const doc = window.parent.document || document;
            doc.querySelectorAll('[data-sarvabodh-ai-voice="true"]').forEach((node) => {
                try {
                    node.pause();
                    node.remove();
                } catch (e) {}
            });
            </script>
            """,
            height=0,
        )
        st.session_state["pending_ai_speech"] = ""
        st.session_state["pending_ai_speech_lang"] = "en-IN"
        st.session_state["pending_ai_speech_audio"] = ""
        return

    pending_text = st.session_state.get("pending_ai_speech", "").strip()
    if not pending_text:
        return

    spoken_text = json.dumps(pending_text)
    spoken_lang = json.dumps(st.session_state.get("pending_ai_speech_lang", "en-IN"))
    spoken_audio = json.dumps(st.session_state.get("pending_ai_speech_audio", ""))
    components.html(
        f"""
        <script>
        const synth = window.parent.speechSynthesis || window.speechSynthesis;
        const doc = window.parent.document || document;
        doc.querySelectorAll('[data-sarvabodh-ai-voice="true"]').forEach((node) => {{
            try {{
                node.pause();
                node.remove();
            }} catch (e) {{}}
        }});

        const inlineAudio = {spoken_audio};
        const detectedLang = {spoken_lang} || "en-IN";

        if (inlineAudio) {{
            const audio = doc.createElement("audio");
            audio.autoplay = true;
            audio.preload = "auto";
            audio.style.display = "none";
            audio.setAttribute("data-sarvabodh-ai-voice", "true");
            audio.src = "data:audio/mp3;base64," + inlineAudio;
            doc.body.appendChild(audio);
            const playAttempt = audio.play();
            if (playAttempt && playAttempt.catch) {{
                playAttempt.catch(() => {{
                    audio.remove();
                }});
            }}
        }} else if (synth) {{
            synth.cancel();
            const utterance = new SpeechSynthesisUtterance({spoken_text});
            const isHinglish = detectedLang === "hi-IN" && /[A-Za-z]/.test({spoken_text});
            utterance.lang = detectedLang;
            utterance.rate = detectedLang === "en-IN" ? 0.89 : (isHinglish ? 0.9 : 0.87);
            utterance.pitch = isHinglish ? 0.9 : 0.88;
            utterance.volume = 1;

            utterance.text = utterance.text
                .replace(/SARVABODH\\.AI/gi, "Sarvabodh AI")
                .replace(/SARVABODH AI/gi, "Sarvabodh AI");

            const preferredNamesByLang = {{
                "en-IN": ["Microsoft Prabhat", "Microsoft Ravi", "Microsoft David", "Microsoft Ryan", "Google UK English Male", "Google US English", "Aaron", "Daniel"],
                "hi-IN": ["Microsoft Hemant", "Microsoft Madhur", "Google Hindi", "Google हिन्दी"],
                "bn-IN": ["Microsoft Basu"],
            }};

            const looksMale = (voice) => {{
                const name = ((voice && voice.name) || "").toLowerCase();
                const maleHints = [
                    "male", "prabhat", "ravi", "david", "ryan", "aaron", "daniel",
                    "hemant", "madhur", "basu", "guy", "man"
                ];
                return maleHints.some((hint) => name.includes(hint));
            }};

            const pickVoice = (langCode) => {{
                const voices = synth.getVoices ? synth.getVoices() : [];
                if (!voices.length) return null;
                const exactPreferred = preferredNamesByLang[langCode] || [];
                for (const name of exactPreferred) {{
                    const match = voices.find(v => v.name && v.name.includes(name));
                    if (match) return match;
                }}
                const normalized = (langCode || "").toLowerCase();
                const exact = voices.find(v => (v.lang || "").toLowerCase() === normalized && looksMale(v))
                    || voices.find(v => (v.lang || "").toLowerCase() === normalized);
                if (exact) return exact;
                const base = normalized.split("-")[0];
                const familyMatch = voices.find(v => (v.lang || "").toLowerCase().startsWith(base) && looksMale(v))
                    || voices.find(v => (v.lang || "").toLowerCase().startsWith(base));
                if (familyMatch) return familyMatch;
                const indianEnglish = voices.find(v => (v.lang || "").toLowerCase().includes("en-in") && looksMale(v))
                    || voices.find(v => (v.lang || "").toLowerCase().includes("en-in"));
                if (indianEnglish) return indianEnglish;
                const english = voices.find(v => (v.lang || "").toLowerCase().startsWith("en") && looksMale(v))
                    || voices.find(v => (v.lang || "").toLowerCase().startsWith("en"));
                return english || voices[0];
            }};

            const selectedVoice = pickVoice(detectedLang);
            if (selectedVoice) {{
                utterance.voice = selectedVoice;
                utterance.lang = selectedVoice.lang || utterance.lang;
            }}

            let hasSpoken = false;
            const speakNow = () => {{
                if (hasSpoken) return;
                hasSpoken = true;
                synth.speak(utterance);
            }};
            if (synth.getVoices && synth.getVoices().length) {{
                speakNow();
            }} else {{
                synth.onvoiceschanged = () => speakNow();
                setTimeout(speakNow, 250);
            }}
        }}

        doc.querySelectorAll('audio, [data-testid="stAudio"]').forEach((node) => {{
            if (node.getAttribute && node.getAttribute("data-sarvabodh-ai-voice") === "true") {{
                return;
            }}
            const wrapper = node.closest('[data-testid="stAudio"]');
            if (wrapper) {{
                wrapper.remove();
            }} else if (node.controls) {{
                node.remove();
            }}
        }});
        </script>
        """,
        height=0,
    )
    st.session_state["pending_ai_speech"] = ""
    st.session_state["pending_ai_speech_lang"] = "en-IN"
    st.session_state["pending_ai_speech_audio"] = ""

def stream_markdown_response(response_stream, user_prompt="", voice_enabled=False):
    placeholder = st.empty()
    speech_placeholder = st.empty()
    _render_streaming_ai_speech(force_stop=True, placeholder=speech_placeholder)
    response_text = ""
    for chunk in response_stream:
        response_text += chunk
        placeholder.markdown(_normalize_markdown_response(response_text) + " |")
        if voice_enabled:
            _render_streaming_ai_speech(
                response_text,
                user_prompt=user_prompt,
                final=False,
                placeholder=speech_placeholder,
            )

    final_text = _normalize_markdown_response(response_text)
    placeholder.markdown(final_text)
    if voice_enabled:
        _render_streaming_ai_speech(
            final_text,
            user_prompt=user_prompt,
            final=True,
            placeholder=speech_placeholder,
        )
    return final_text


def handle_main_chat_turn(user_message, input_language_hint=None):
    prompt = (user_message or "").strip()
    if not prompt:
        st.warning("Please enter a message.")
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with st.chat_message("user"):
        st.write(f"{prompt} ({timestamp})")

    with st.spinner("Thinking..."):
        response_stream = gemma_chatbot(prompt, input_language_hint=input_language_hint)
        with st.chat_message("assistant"):
            bot_response = stream_markdown_response(
                response_stream,
                user_prompt=prompt,
                voice_enabled=st.session_state.get("ai_voice_enabled", True),
            )

    st.session_state["history"].append({
        "user": prompt,
        "bot": bot_response,
        "timestamp": timestamp
    })

def handle_contextual_chat_turn(user_message, context, history_key, source_ids=None, context_mode="general"):
    prompt = (user_message or "").strip()
    if not prompt:
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with st.chat_message("user"):
        st.write(f"{prompt} ({timestamp})")

    with st.spinner("Thinking..."):
        effective_context = context
        retrieval_hits = []
        if source_ids:
            retrieved_context, retrieval_hits = _retrieve_context_from_qdrant(prompt, source_ids)
            if retrieved_context:
                overview_context = _context_overview_snippet(context, context_mode=context_mode)
                if overview_context:
                    effective_context = (
                        f"{overview_context}\n\nRelevant excerpts:\n{retrieved_context}"
                    ).strip()
                else:
                    effective_context = retrieved_context

        response_stream = gemma_chatbot(prompt, context=effective_context, context_mode=context_mode)
        with st.chat_message("assistant"):
            bot_response = stream_markdown_response(
                response_stream,
                user_prompt=prompt,
                voice_enabled=st.session_state.get("ai_voice_enabled", True),
            )
            citations = _citation_entries_from_hits(retrieval_hits)
            if citations:
                _render_citations(citations)

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    st.session_state[history_key].append({
        "user": prompt,
        "bot": bot_response,
        "timestamp": timestamp,
        "citations": _citation_entries_from_hits(retrieval_hits),
    })


def handle_media_frame_chat_turn(user_message, frame_samples, history_key, media_label="", context=""):
    prompt = (user_message or "").strip()
    if not prompt:
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with st.chat_message("user"):
        st.write(f"{prompt} ({timestamp})")

    with st.spinner("Analyzing frames..."):
        response_stream = gemma_media_frame_chatbot(
            prompt,
            frame_samples=frame_samples,
            media_label=media_label,
            context=context,
        )
        with st.chat_message("assistant"):
            bot_response = stream_markdown_response(
                response_stream,
                user_prompt=prompt,
                voice_enabled=st.session_state.get("ai_voice_enabled", True),
            )

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    st.session_state[history_key].append({
        "user": prompt,
        "bot": bot_response,
        "timestamp": timestamp,
    })


def render_chat_history(history_items):
    for chat in history_items:
        with st.chat_message("user"):
            st.write(f"{chat['user']} ({chat['timestamp']})")
        with st.chat_message("assistant"):
            st.markdown(chat['bot'])
            if chat.get("citations"):
                _render_citations(chat["citations"])
            if chat.get("research_trace"):
                _render_research_trace(chat["research_trace"])

# ---------------------------
# Streamlit App Layout
# ---------------------------

# Initialize session state for tracking speaking status and input
if 'is_speaking' not in st.session_state:
    st.session_state['is_speaking'] = False
if 'user_input' not in st.session_state:
    st.session_state['user_input'] = ""
if 'ai_voice_enabled' not in st.session_state:
    st.session_state['ai_voice_enabled'] = True
if 'pending_ai_speech' not in st.session_state:
    st.session_state['pending_ai_speech'] = ""
if 'pending_ai_speech_lang' not in st.session_state:
    st.session_state['pending_ai_speech_lang'] = "en-IN"
if 'pending_ai_speech_audio' not in st.session_state:
    st.session_state['pending_ai_speech_audio'] = ""
if 'document_history' not in st.session_state:
    st.session_state['document_history'] = []
if 'website_history' not in st.session_state:
    st.session_state['website_history'] = []
if 'video_history' not in st.session_state:
    st.session_state['video_history'] = []
if 'research_history' not in st.session_state:
    st.session_state['research_history'] = []
if 'last_document_question' not in st.session_state:
    st.session_state['last_document_question'] = ""
if 'last_website_question' not in st.session_state:
    st.session_state['last_website_question'] = ""
if 'last_video_question' not in st.session_state:
    st.session_state['last_video_question'] = ""
if 'last_research_question' not in st.session_state:
    st.session_state['last_research_question'] = ""
if 'document_signature' not in st.session_state:
    st.session_state['document_signature'] = ""
if 'document_text' not in st.session_state:
    st.session_state['document_text'] = ""
if 'document_source_ids' not in st.session_state:
    st.session_state['document_source_ids'] = []
if 'document_sources_meta' not in st.session_state:
    st.session_state['document_sources_meta'] = []
if 'document_indexing_messages' not in st.session_state:
    st.session_state['document_indexing_messages'] = []
if 'website_source_ids' not in st.session_state:
    st.session_state['website_source_ids'] = []
if 'website_label' not in st.session_state:
    st.session_state['website_label'] = ""
if 'website_indexing_message' not in st.session_state:
    st.session_state['website_indexing_message'] = ""
if 'website_indexing_ok' not in st.session_state:
    st.session_state['website_indexing_ok'] = True
if 'media_signature' not in st.session_state:
    st.session_state['media_signature'] = ""
if 'media_source_ids' not in st.session_state:
    st.session_state['media_source_ids'] = []
if 'media_transcript' not in st.session_state:
    st.session_state['media_transcript'] = ""
if 'media_label' not in st.session_state:
    st.session_state['media_label'] = ""
if 'media_audio_path' not in st.session_state:
    st.session_state['media_audio_path'] = ""
if 'media_frame_samples' not in st.session_state:
    st.session_state['media_frame_samples'] = []
if 'media_indexing_message' not in st.session_state:
    st.session_state['media_indexing_message'] = ""
if 'media_indexing_ok' not in st.session_state:
    st.session_state['media_indexing_ok'] = True


def _sync_ai_voice_widget(widget_key):
    st.session_state["ai_voice_enabled"] = bool(st.session_state.get(widget_key, True))


def render_ai_voice_toggle(widget_key, label="Voice Playback"):
    current_value = bool(st.session_state.get("ai_voice_enabled", True))
    if st.session_state.get(widget_key) != current_value:
        st.session_state[widget_key] = current_value
    st.toggle(label, key=widget_key, on_change=_sync_ai_voice_widget, args=(widget_key,))

RIGHT_PANEL_BG = _file_to_base64("right_panel_bg.jpeg")
BRAND_LOGO_B64 = _file_to_base64("brand_logo.png")
st.markdown(
    f"""
    <div
        class="app-right-panel-bg"
        aria-hidden="true"
        style="position:fixed; inset:0; z-index:0; pointer-events:none; overflow:hidden;"
    >
        <img
            src="data:image/jpeg;base64,{RIGHT_PANEL_BG}"
            alt=""
            style="width:100%; height:100%; object-fit:cover; object-position:center center; display:block; filter:saturate(1.03) contrast(1.02);"
        >
        <div style="position:absolute; inset:0; background:linear-gradient(180deg, rgba(5, 10, 22, 0.10) 0%, rgba(6, 12, 22, 0.20) 100%);"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Modern premium styling with stronger visual hierarchy
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Sora:wght@500;600;700;800&display=swap');
:root {
    --bg-0: #071018;
    --bg-1: #0b1621;
    --bg-2: #0f1f2d;
    --surface: rgba(10, 20, 30, 0.72);
    --surface-strong: rgba(8, 17, 26, 0.88);
    --surface-soft: rgba(14, 25, 37, 0.56);
    --line: rgba(183, 214, 236, 0.16);
    --line-strong: rgba(190, 224, 246, 0.28);
    --text: #eef6fb;
    --muted: #9eb4c5;
    --accent: #22c7a8;
    --accent-2: #f2b24f;
    --accent-3: #ff7e5f;
    --shadow: 0 26px 60px rgba(0, 0, 0, 0.30);
}
html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    text-rendering: optimizeLegibility;
}
body {
    overflow-x: hidden;
}
.stApp {
    font-family: 'Manrope', sans-serif;
    background:
        radial-gradient(circle at 12% 12%, rgba(34, 199, 168, 0.14) 0%, transparent 30%),
        radial-gradient(circle at 88% 20%, rgba(242, 178, 79, 0.14) 0%, transparent 28%),
        linear-gradient(180deg, #071018 0%, #0a1621 100%);
    overflow-x: hidden;
}
[data-testid="stAppViewContainer"] > .main {
    position: relative;
    background-color: transparent;
    overflow-x: hidden;
    min-height: 100vh;
}
[data-testid="stAppViewContainer"] > .main .app-right-panel-bg::after {
    content: "";
    position: absolute;
    inset: 0;
    background:
        linear-gradient(180deg, rgba(3, 9, 16, 0.34) 0%, rgba(5, 12, 18, 0.54) 100%),
        radial-gradient(circle at 15% 20%, rgba(34, 199, 168, 0.10) 0%, transparent 24%),
        radial-gradient(circle at 82% 16%, rgba(242, 178, 79, 0.14) 0%, transparent 28%);
}
[data-testid="stAppViewContainer"] > .main .app-right-panel-bg img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center center;
    filter: saturate(1.02) contrast(1.03) brightness(0.78);
}
[data-testid="stAppViewContainer"] > .main .block-container {
    position: relative;
    z-index: 1;
    min-height: 100vh;
    max-width: 1260px;
    padding-top: 1.25rem;
    padding-bottom: 3.25rem;
    padding-left: 1.25rem;
    padding-right: 1.25rem;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stToolbar"] {
    right: 1rem;
}
[data-testid="stSidebar"][aria-expanded="true"] {
    background:
        linear-gradient(180deg, rgba(8, 15, 23, 0.96) 0%, rgba(10, 18, 26, 0.94) 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06);
    box-shadow: 12px 0 48px rgba(0, 0, 0, 0.18);
}
[data-testid="stSidebar"][aria-expanded="false"] {
    min-width: 3.7rem !important;
    max-width: 3.7rem !important;
    background: rgba(8, 15, 23, 0.98) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06);
}
[data-testid="stSidebarContent"] {
    padding-top: 1rem;
    padding-left: 0.9rem;
    padding-right: 0.9rem;
    height: 100vh !important;
    overflow-y: auto !important;
    scrollbar-width: thin;
    scrollbar-color: rgba(161, 191, 211, 0.55) rgba(255, 255, 255, 0.06);
}
[data-testid="stSidebar"] * {
    text-shadow: none !important;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar {
    width: 10px;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-track {
    background: rgba(255, 255, 255, 0.04);
    border-radius: 999px;
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb {
    background: rgba(161, 191, 211, 0.42);
    border-radius: 999px;
    border: 2px solid rgba(8, 15, 23, 0.95);
}
[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb:hover {
    background: rgba(183, 214, 236, 0.62);
}
.sidebar-brand-shell {
    display: grid;
    gap: 1rem;
    margin-bottom: 1.1rem;
}
.sidebar-brand-logo-wrap {
    position: relative;
    display: grid;
    place-items: center;
    border-radius: 24px;
    padding: 0.85rem;
    overflow: hidden;
    background:
        linear-gradient(145deg, rgba(19, 36, 51, 0.92), rgba(8, 16, 24, 0.94)),
        radial-gradient(circle at 20% 20%, rgba(34, 199, 168, 0.12), transparent 30%);
    border: 1px solid rgba(185, 217, 236, 0.14);
    box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,0.06);
}
.sidebar-brand-logo {
    position: relative;
    z-index: 2;
    width: 100%;
    max-width: 260px;
    border-radius: 18px;
    filter: drop-shadow(0 12px 24px rgba(0,0,0,0.28));
}
.sidebar-brand-light {
    position: absolute;
    width: 10rem;
    height: 10rem;
    border-radius: 999px;
    filter: blur(34px);
    opacity: 0.38;
    z-index: 1;
    animation: floatGlow 8s ease-in-out infinite;
}
.sidebar-brand-light-a {
    top: -1.5rem;
    left: -1.8rem;
    background: radial-gradient(circle, rgba(34, 199, 168, 0.86) 0%, rgba(34, 199, 168, 0.02) 68%, transparent 100%);
}
.sidebar-brand-light-b {
    right: -1rem;
    bottom: -1.2rem;
    background: radial-gradient(circle, rgba(242, 178, 79, 0.78) 0%, rgba(242, 178, 79, 0.04) 68%, transparent 100%);
    animation-delay: 2.4s;
}
.sidebar-brand-lightning {
    position: absolute;
    inset: 0;
    z-index: 1;
    background:
        linear-gradient(118deg, transparent 0%, rgba(255,255,255,0.04) 34%, rgba(34, 199, 168, 0.16) 47%, rgba(242, 178, 79, 0.12) 54%, transparent 68%);
    mix-blend-mode: screen;
    animation: pulseSweep 7s ease-in-out infinite;
}
.sidebar-brand-title {
    position: relative;
    font-family: 'Sora', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    line-height: 1.06;
    color: var(--text);
}
.sidebar-brand-subtitle {
    color: var(--muted);
    font-size: 0.95rem;
    line-height: 1.6;
}
.sidebar-panel {
    padding: 1rem 1rem 1.05rem;
    border-radius: 22px;
    border: 1px solid rgba(255,255,255,0.08);
    background:
        linear-gradient(180deg, rgba(16, 28, 40, 0.94) 0%, rgba(8, 16, 24, 0.90) 100%);
    box-shadow: 0 18px 40px rgba(0,0,0,0.24), inset 0 1px 0 rgba(255,255,255,0.05);
}
.sidebar-panel + .sidebar-panel {
    margin-top: 0.9rem;
}
.sidebar-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.58rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: #dff9f3;
    background: rgba(34, 199, 168, 0.14);
    border: 1px solid rgba(34, 199, 168, 0.20);
}
.sidebar-panel h3 {
    font-family: 'Sora', sans-serif;
    margin: 0.9rem 0 0.4rem;
    font-size: 1rem;
    color: var(--text);
}
.sidebar-panel p,
.sidebar-panel li,
.sidebar-panel div {
    color: var(--muted);
    line-height: 1.65;
    font-size: 0.94rem;
}
.sidebar-pill-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.85rem;
}
.sidebar-pill {
    padding: 0.42rem 0.66rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--text);
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.08);
}
.sidebar-feature-list {
    display: grid;
    gap: 0.62rem;
    margin-top: 0.8rem;
}
.sidebar-feature-item {
    display: grid;
    gap: 0.18rem;
    padding-left: 0.9rem;
    position: relative;
}
.sidebar-feature-item::before {
    content: "";
    position: absolute;
    top: 0.62rem;
    left: 0;
    width: 0.42rem;
    height: 0.42rem;
    border-radius: 999px;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    box-shadow: 0 0 0 4px rgba(34, 199, 168, 0.10);
}
.sidebar-feature-item strong {
    color: var(--text);
    font-size: 0.9rem;
}
[data-testid="stChatInput"] {
    position: sticky;
    bottom: 0.75rem;
    z-index: 5;
}
[data-testid="stChatInput"] > div {
    background:
        linear-gradient(180deg, rgba(10, 20, 30, 0.92) 0%, rgba(8, 16, 24, 0.88) 100%);
    border: 1px solid rgba(200, 226, 244, 0.12);
    border-radius: 22px;
    box-shadow: 0 22px 38px rgba(0,0,0,0.26);
    backdrop-filter: blur(14px);
}
[data-testid="stChatInput"] textarea {
    color: var(--text) !important;
}
[data-testid="stAppViewContainer"] > .main h1,
[data-testid="stAppViewContainer"] > .main h2,
[data-testid="stAppViewContainer"] > .main h3 {
    font-family: 'Sora', sans-serif;
    color: var(--text) !important;
    letter-spacing: -0.02em;
}
[data-testid="stAppViewContainer"] > .main p,
[data-testid="stAppViewContainer"] > .main li,
[data-testid="stAppViewContainer"] > .main label,
[data-testid="stAppViewContainer"] > .main span,
[data-testid="stAppViewContainer"] > .main .stMarkdown {
    color: var(--text) !important;
    line-height: 1.72;
}
.stChatMessage {
    border-radius: 24px;
    padding: 18px 20px;
    margin-bottom: 16px;
    border: 1px solid rgba(255,255,255,0.12);
    background:
        linear-gradient(180deg, rgba(12, 24, 35, 0.86) 0%, rgba(8, 17, 26, 0.78) 100%) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: var(--shadow);
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}
.stChatMessage:hover {
    transform: translateY(-2px);
    border-color: rgba(242, 178, 79, 0.24);
    box-shadow: 0 26px 50px rgba(0, 0, 0, 0.34), 0 0 0 1px rgba(34, 199, 168, 0.06);
}
[data-testid="stChatMessageAvatarUser"] + div .stChatMessage {
    background:
        linear-gradient(180deg, rgba(17, 33, 42, 0.92) 0%, rgba(12, 23, 31, 0.84) 100%) !important;
}
[data-testid="stAppViewContainer"] > .main .stChatMessage p,
[data-testid="stAppViewContainer"] > .main .stChatMessage li,
[data-testid="stAppViewContainer"] > .main .stChatMessage span,
[data-testid="stAppViewContainer"] > .main .stChatMessage [data-testid="stMarkdownContainer"] {
    color: var(--text) !important;
    font-size: 1rem !important;
    line-height: 1.72 !important;
}
[data-testid="stAppViewContainer"] > .main [data-baseweb="input"] > div,
[data-testid="stAppViewContainer"] > .main [data-baseweb="textarea"] > div,
[data-testid="stAppViewContainer"] > .main [data-baseweb="select"] > div {
    background:
        linear-gradient(180deg, rgba(10, 19, 28, 0.88) 0%, rgba(9, 17, 25, 0.84) 100%) !important;
    border: 1px solid rgba(200, 226, 244, 0.16) !important;
    border-radius: 18px !important;
    box-shadow: 0 14px 30px rgba(0,0,0,0.22);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}
[data-testid="stAppViewContainer"] > .main [data-baseweb="input"] input,
[data-testid="stAppViewContainer"] > .main [data-baseweb="textarea"] textarea,
[data-testid="stAppViewContainer"] > .main [data-baseweb="select"] input {
    color: var(--text) !important;
    font-weight: 600 !important;
}
[data-testid="stAppViewContainer"] > .main input::placeholder,
[data-testid="stAppViewContainer"] > .main textarea::placeholder {
    color: #b2c3d0 !important;
    opacity: 1 !important;
}
.stButton > button {
    position: relative;
    background: linear-gradient(135deg, #12be9d 0%, #1d7ef0 100%);
    color: white !important;
    border: 0 !important;
    border-radius: 16px;
    min-height: 3rem;
    padding: 0.7rem 1.15rem;
    font-weight: 800;
    letter-spacing: 0.01em;
    box-shadow: 0 18px 34px rgba(17, 113, 189, 0.30);
    transition: transform 0.22s ease, box-shadow 0.22s ease, filter 0.22s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    filter: brightness(1.05);
    box-shadow: 0 24px 38px rgba(17, 113, 189, 0.38);
}
.stButton > button:active {
    transform: translateY(0);
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.62rem;
    overflow: visible !important;
    flex-wrap: wrap !important;
    padding-bottom: 0.7rem;
}
[data-testid="stTabs"] button[data-baseweb="tab"] {
    min-height: 50px;
    padding: 0.62rem 0.98rem;
    border-radius: 16px;
    background: linear-gradient(180deg, rgba(13, 24, 34, 0.92) 0%, rgba(10, 19, 27, 0.86) 100%);
    border: 1px solid rgba(190, 220, 240, 0.10);
    box-shadow: 0 14px 30px rgba(0,0,0,0.22);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}
[data-testid="stTabs"] button[data-baseweb="tab"] > div {
    font-size: 0.9rem;
    font-weight: 800;
    color: var(--text) !important;
    line-height: 1.2;
    white-space: normal;
    text-align: center;
}
[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(34, 199, 168, 0.18) 0%, rgba(29, 126, 240, 0.22) 100%);
    border-color: rgba(131, 219, 206, 0.34);
    box-shadow: 0 18px 34px rgba(17, 113, 189, 0.20);
}
[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
    transform: translateY(-2px);
    border-color: rgba(242, 178, 79, 0.26);
}
[data-baseweb="switch"] > div {
    background: linear-gradient(180deg, rgba(11, 20, 29, 0.92) 0%, rgba(8, 17, 24, 0.84) 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
}
[data-baseweb="switch"] [aria-checked="true"],
button[role="switch"][aria-checked="true"] {
    background: linear-gradient(180deg, rgba(34, 199, 168, 0.96) 0%, rgba(29, 126, 240, 0.96) 100%) !important;
    border-color: rgba(121, 220, 205, 0.34) !important;
}
.stAlert {
    border-radius: 18px !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    background: linear-gradient(180deg, rgba(11, 21, 31, 0.92) 0%, rgba(9, 17, 26, 0.88) 100%) !important;
    box-shadow: 0 16px 30px rgba(0,0,0,0.22);
}
[data-testid="stAppViewContainer"] > .main hr {
    border-color: rgba(255,255,255,0.10) !important;
}
.stMarkdown ul,
.stMarkdown ol {
    padding-left: 1.15rem;
}
.stMarkdown li + li {
    margin-top: 0.34rem;
}
@keyframes floatGlow {
    0%, 100% { transform: translate3d(0, 0, 0); opacity: 0.34; }
    50% { transform: translate3d(10px, -8px, 0); opacity: 0.48; }
}
@keyframes pulseSweep {
    0%, 100% { opacity: 0.16; }
    50% { opacity: 0.40; }
}
@media (max-width: 980px) {
}
@media (max-width: 760px) {
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding-left: 0.85rem;
        padding-right: 0.85rem;
    }
    [data-testid="stAppViewContainer"] > .main h1,
    [data-testid="stAppViewContainer"] > .main h2,
    [data-testid="stAppViewContainer"] > .main h3 {
        letter-spacing: -0.01em;
    }
    .stChatMessage {
        border-radius: 18px;
        padding: 14px 15px;
        margin-bottom: 12px;
    }
    [data-testid="stAppViewContainer"] > .main .stChatMessage p,
    [data-testid="stAppViewContainer"] > .main .stChatMessage li,
    [data-testid="stAppViewContainer"] > .main .stChatMessage span,
    [data-testid="stAppViewContainer"] > .main .stChatMessage [data-testid="stMarkdownContainer"] {
        font-size: 0.95rem !important;
        line-height: 1.62 !important;
    }
    [data-testid="stChatInput"] {
        bottom: 0.45rem;
    }
    [data-testid="stChatInput"] > div {
        border-radius: 18px;
        box-shadow: 0 16px 28px rgba(0,0,0,0.24);
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.5rem;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"] {
        width: 100%;
        min-width: 0;
        min-height: 46px;
        padding: 0.55rem 0.62rem;
        border-radius: 14px;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"] > div {
        font-size: 0.8rem;
        line-height: 1.15;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
}
@media (max-width: 640px) {
    [data-testid="stSidebar"][aria-expanded="true"] {
        min-width: min(92vw, 360px) !important;
        max-width: min(92vw, 360px) !important;
    }
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding-top: 0.95rem;
        padding-left: 0.72rem;
        padding-right: 0.72rem;
    }
    .sidebar-brand-title {
        font-size: 1.55rem;
    }
    .sidebar-brand-subtitle {
        font-size: 0.88rem;
        line-height: 1.5;
    }
    .sidebar-panel {
        border-radius: 20px;
        padding: 0.9rem 0.9rem 0.95rem;
    }
    .sidebar-panel p,
    .sidebar-panel li,
    .sidebar-panel div {
        font-size: 0.9rem;
        line-height: 1.55;
    }
    .stButton > button {
        width: 100%;
        min-height: 2.9rem;
        padding: 0.68rem 0.9rem;
    }
    [data-testid="stAppViewContainer"] > .main [data-baseweb="input"] input,
    [data-testid="stAppViewContainer"] > .main [data-baseweb="textarea"] textarea,
    [data-testid="stAppViewContainer"] > .main [data-baseweb="select"] input {
        font-size: 16px !important;
    }
    [data-testid="stAppViewContainer"] > .main textarea {
        min-height: 120px;
    }
    [data-testid="stExpander"] {
        border-radius: 16px;
    }
}
</style>
""".replace("__RIGHT_PANEL_BG__", RIGHT_PANEL_BG), unsafe_allow_html=True)

# Initialize session state for chat history and user activity
if 'history' not in st.session_state:
    st.session_state['history'] = []
if 'activity' not in st.session_state:
    st.session_state['activity'] = []

with st.sidebar:
    active_source_count = (
        len(st.session_state.get('document_source_ids', []))
        + len(st.session_state.get('website_source_ids', []))
        + len(st.session_state.get('media_source_ids', []))
    )
    stored_source_count = len(_list_qdrant_indexed_sources())
    sidebar_research_count = len(st.session_state.get("research_history", []))
    st.markdown(f"""
        <div class="sidebar-brand-shell">
            <div class="sidebar-brand-logo-wrap">
                <div class="sidebar-brand-light sidebar-brand-light-a"></div>
                <div class="sidebar-brand-light sidebar-brand-light-b"></div>
                <div class="sidebar-brand-lightning"></div>
                <img class="sidebar-brand-logo" src="data:image/png;base64,{BRAND_LOGO_B64}" alt="SARVABODH.AI logo" />
            </div>
            <div class="sidebar-brand-title">SARVABODH.AI</div>
            <div class="sidebar-brand-subtitle">Local AI workspace for chat, document Q&amp;A, website Q&amp;A, media transcripts, translation, SQL, and source-based research.</div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sidebar-panel">
            <span class="sidebar-kicker">Built By</span>
            <h3>Shashwat Mishra</h3>
            <p>This app is being built and refined by Shashwat Mishra.</p>
            <div class="sidebar-pill-grid">
                <span class="sidebar-pill"><a href="https://www.linkedin.com/in/sm980/" target="_blank" style="color:inherit; text-decoration:none;">LinkedIn Profile</a></span>
            </div>
        </div>
        <div class="sidebar-panel">
            <span class="sidebar-kicker">Current State</span>
            <h3>What is available right now</h3>
            <p>These counts are based on the current session and the sources already stored in Qdrant.</p>
            <div class="sidebar-pill-grid">
                <span class="sidebar-pill">{active_source_count} loaded in this session</span>
                <span class="sidebar-pill">{stored_source_count} stored in Qdrant</span>
                <span class="sidebar-pill">{sidebar_research_count} research runs in this session</span>
            </div>
        </div>
        <div class="sidebar-panel">
            <span class="sidebar-kicker">Installed Components</span>
            <div class="sidebar-feature-list">
                <div class="sidebar-feature-item">
                    <strong>LangChain Layer</strong>
                    <div>Used for text splitting, embeddings, and model wrappers.</div>
                </div>
                <div class="sidebar-feature-item">
                    <strong>LangGraph Flow</strong>
                    <div>Used for multi-step research orchestration.</div>
                </div>
                <div class="sidebar-feature-item">
                    <strong>CrewAI Research</strong>
                    <div>Available as an optional multi-role research mode.</div>
                </div>
                <div class="sidebar-feature-item">
                    <strong>Qdrant Core</strong>
                    <div>Stores indexed document, website, and media chunks.</div>
                </div>
            </div>
        </div>
        <div class="sidebar-panel">
            <span class="sidebar-kicker">How Research Works</span>
            <div class="sidebar-feature-list">
                <div class="sidebar-feature-item">
                    <strong>Step 1</strong>
                    <div>Load a document, website, or media file so it can be indexed.</div>
                </div>
                <div class="sidebar-feature-item">
                    <strong>Step 2</strong>
                    <div>Open Research Agent and select one or more indexed sources.</div>
                </div>
                <div class="sidebar-feature-item">
                    <strong>Step 3</strong>
                    <div>Ask a research question and the app retrieves evidence from Qdrant.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
# Tabs for different functionalities
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["Chat", "Documents", "Websites", 
     "Media", "Translate", "SQL", "Research"]
)

# ---------------------------
# Tab 1: Chat with AI-BOT
# ---------------------------
with tab1:
    st.subheader("Chat")
    st.caption("Type a message below to start or continue the conversation.")

    controls_col, spacer_col = st.columns([0.95, 2.05], gap="large")
    with controls_col:
        render_ai_voice_toggle("main_ai_voice_toggle")
        if st.button("Clear Chat", key="clear_main_chat"):
            st.session_state["history"] = []
            st.rerun()

    if st.session_state['history']:
        render_chat_history(st.session_state['history'])

    typed_prompt = st.chat_input("Type your message...")
    if typed_prompt:
        handle_main_chat_turn(typed_prompt)

    render_ai_speech()

# ---------------------------
# Tab 2: Chat with Documents
# ---------------------------
with tab2:
    st.subheader("Chat with Documents")
    st.caption("Upload documents, then ask questions about their content.")
    doc_voice_col, doc_spacer_col = st.columns([0.95, 2.05], gap="large")
    with doc_voice_col:
        render_ai_voice_toggle("documents_ai_voice_toggle")
    if st.session_state.pop("clear_document_question_input", False):
        st.session_state["document_question_input"] = ""

    uploaded_files = st.file_uploader("Upload Documents", type=["pdf", "docx", "pptx", "xlsx"], accept_multiple_files=True)

    if uploaded_files:
        with st.spinner("Processing documents..."):
            uploaded_signature = "|".join(
                sorted(
                    f"{uploaded_file.name}:{_hash_bytes(_read_uploaded_file_bytes(uploaded_file))}"
                    for uploaded_file in uploaded_files
                )
            )
            if uploaded_signature != st.session_state['document_signature']:
                processed_documents = _prepare_document_sources(uploaded_files)
                st.session_state['document_signature'] = uploaded_signature
                st.session_state['document_text'] = processed_documents["text"]
                st.session_state['document_source_ids'] = processed_documents["source_ids"]
                st.session_state['document_sources_meta'] = processed_documents["documents"]
                st.session_state['document_indexing_messages'] = processed_documents["indexing_messages"]

        if st.session_state['document_text']:
            st.success("Documents processed successfully.")

            for indexing_message in st.session_state['document_indexing_messages']:
                if not indexing_message.get("ok"):
                    st.warning(indexing_message.get("message", "Document indexing failed."))

            st.text_area("Extracted Text:", st.session_state['document_text'], height=300)

            user_input_doc = st.text_input(
                "Ask questions about the document content:",
                placeholder="Type your question and press Enter...",
                key="document_question_input",
            ).strip()

            if user_input_doc and user_input_doc != st.session_state['last_document_question']:
                st.session_state['last_document_question'] = user_input_doc
                handle_contextual_chat_turn(
                    user_input_doc,
                    st.session_state['document_text'],
                    'document_history',
                    source_ids=st.session_state['document_source_ids'],
                    context_mode="document",
                )
                st.session_state["clear_document_question_input"] = True
                st.rerun()

            if st.session_state['document_history']:
                render_chat_history(st.session_state['document_history'])
    if not uploaded_files:
        st.session_state['document_signature'] = ""
        st.session_state['document_text'] = ""
        st.session_state['document_source_ids'] = []
        st.session_state['document_sources_meta'] = []
        st.session_state['document_indexing_messages'] = []

# ---------------------------
# Tab 3: Chat with Websites
# ---------------------------
with tab3:
    st.subheader("Chat with Websites")
    st.caption("Enter a website URL, fetch the content, then ask questions about it.")
    web_voice_col, web_spacer_col = st.columns([0.95, 2.05], gap="large")
    with web_voice_col:
        render_ai_voice_toggle("websites_ai_voice_toggle")
    if st.session_state.pop("clear_website_question_input", False):
        st.session_state["website_question_input"] = ""

    url = st.text_input("Enter the website URL:", placeholder="https://example.com")

    if 'website_text' not in st.session_state:
        st.session_state['website_text'] = ""

    if st.button("Fetch Website Content", key="fetch_website"):
        if url:
            website_text = extract_website_text(url)
            if website_text:
                website_hash = _hash_text(website_text)
                source_id = f"website:{website_hash}"
                indexing_result = _index_text_source(
                    source_id=source_id,
                    source_type="website",
                    source_label=url,
                    text=website_text,
                    extra_payload={
                        "url": url,
                        "content_hash": website_hash,
                    },
                )
                st.success("Website content fetched successfully.")
                st.session_state['website_text'] = website_text
                st.session_state['website_source_ids'] = [source_id]
                st.session_state['website_label'] = url
                st.session_state['website_indexing_message'] = indexing_result.get("message", "")
                st.session_state['website_indexing_ok'] = indexing_result.get("ok", False)
            else:
                st.warning("Failed to fetch content from the URL. Please check the link and try again.")
        else:
            st.warning("Please enter a URL.")

    if st.session_state['website_text']:
        if st.session_state['website_indexing_message'] and not st.session_state['website_indexing_ok']:
            st.warning(st.session_state['website_indexing_message'])
        st.text_area("Website Content:", st.session_state['website_text'], height=300)
        user_input_web = st.text_input(
            "Ask questions about the website content:",
            placeholder="Type your question and press Enter...",
            key="website_question_input",
        ).strip()

        if user_input_web and user_input_web != st.session_state['last_website_question']:
            st.session_state['last_website_question'] = user_input_web
            handle_contextual_chat_turn(
                user_input_web,
                st.session_state['website_text'],
                'website_history',
                source_ids=st.session_state['website_source_ids'],
                context_mode="website",
            )
            st.session_state["clear_website_question_input"] = True
            st.rerun()

        if st.session_state['website_history']:
            render_chat_history(st.session_state['website_history'])

# ---------------------------
# Tab 4: Chat with Media
# ---------------------------
with tab4:
    st.subheader("Chat with Media")
    st.caption("Upload a video, generate audio and visual context, then ask questions about it.")
    media_voice_col, media_spacer_col = st.columns([0.95, 2.05], gap="large")
    with media_voice_col:
        render_ai_voice_toggle("media_ai_voice_toggle")
    if st.session_state.pop("clear_video_question_input", False):
        st.session_state["video_question_input"] = ""

    uploaded_video = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov"])

    if uploaded_video:
        video_signature = f"{uploaded_video.name}:{_hash_bytes(_read_uploaded_file_bytes(uploaded_video))}"
        if video_signature != st.session_state['media_signature']:
            with st.spinner("Analyzing video and building media context..."):
                audio_file_path = extract_audio_from_video(uploaded_video)
                prepared_media = _prepare_media_source(uploaded_video, audio_file_path)
                st.session_state['media_signature'] = video_signature
                st.session_state['media_source_ids'] = [prepared_media["source_id"]] if prepared_media["indexing_result"].get("ok", False) else []
                st.session_state['media_transcript'] = prepared_media["transcript"]
                st.session_state['media_label'] = uploaded_video.name
                st.session_state['media_indexing_message'] = prepared_media["indexing_result"].get("message", "")
                st.session_state['media_indexing_ok'] = prepared_media["indexing_result"].get("ok", False)
                st.session_state['media_audio_path'] = audio_file_path or ""
                st.session_state['media_frame_samples'] = prepared_media.get("frame_samples", [])

        if st.session_state.get('media_audio_path') and os.path.exists(st.session_state['media_audio_path']):
            st.success("Audio extracted from video successfully.")
            st.audio(st.session_state['media_audio_path'], format='audio/aac')
        elif st.session_state['media_indexing_ok']:
            st.info("No audio track was detected. Using visual video analysis for answers.")

        if st.session_state['media_indexing_message'] and not st.session_state['media_indexing_ok']:
            st.warning(st.session_state['media_indexing_message'])
        elif st.session_state['media_indexing_message']:
            st.success(st.session_state['media_indexing_message'])

        if st.session_state.get('media_frame_samples'):
            st.caption("Analyzed key frames")
            frame_columns = st.columns(min(len(st.session_state['media_frame_samples']), 4))
            for index, frame_sample in enumerate(st.session_state['media_frame_samples'][:4]):
                frame_bytes = base64.b64decode(frame_sample.get("image_base64", ""))
                with frame_columns[index]:
                    st.image(frame_bytes, caption=frame_sample.get("timestamp_label", f"Frame {index + 1}"), use_container_width=True)

        if st.session_state['media_transcript']:
            st.text_area("Media Context:", st.session_state['media_transcript'], height=240)

        can_ask_media_question = bool(st.session_state['media_transcript'] or st.session_state.get('media_frame_samples'))
        if can_ask_media_question and not st.session_state['media_transcript']:
            st.info("You can still ask questions from the video frames below, for example: what is happening, what objects are visible, what robot is shown, or what changes across the frames.")

        if can_ask_media_question:
            user_input_video = st.text_input(
                "Ask about the video or the analyzed frames:",
                placeholder="Type your question and press Enter...",
                key="video_question_input",
            ).strip()

            if user_input_video and user_input_video != st.session_state['last_video_question']:
                st.session_state['last_video_question'] = user_input_video
                if st.session_state['media_transcript']:
                    handle_contextual_chat_turn(
                        user_input_video,
                        st.session_state['media_transcript'],
                        'video_history',
                        source_ids=st.session_state['media_source_ids'],
                        context_mode="media",
                    )
                else:
                    handle_media_frame_chat_turn(
                        user_input_video,
                        st.session_state.get('media_frame_samples', []),
                        'video_history',
                        media_label=st.session_state.get('media_label', ''),
                        context=st.session_state.get('media_transcript', ''),
                    )
                st.session_state["clear_video_question_input"] = True
                st.rerun()

            if st.session_state['video_history']:
                render_chat_history(st.session_state['video_history'])
    if not uploaded_video:
        st.session_state['media_signature'] = ""
        st.session_state['media_source_ids'] = []
        st.session_state['media_transcript'] = ""
        st.session_state['media_label'] = ""
        st.session_state['media_audio_path'] = ""
        st.session_state['media_frame_samples'] = []
        st.session_state['media_indexing_message'] = ""
        st.session_state['media_indexing_ok'] = True

# ---------------------------
# Tab 5: AI Translator
# ---------------------------
with tab5:
    st.subheader("AI Translator")
    st.caption("Enter text or upload a file, then get the translated result back in the same file format.")

    # Text input for translation
    translation_input = st.text_area("Enter text to translate:", "")

    # File uploader for supported documents
    uploaded_file_translator = st.file_uploader(
        "Or upload a document:",
        type=["pdf", "docx", "pptx", "xlsx", "txt"],
    )

    # Language selection
    languages = ["en", "hi", "es", "fr", "de", "bn", "ta", "te"]  # Add more languages as needed
    target_language = st.selectbox("Select target language:", languages)

    # Button to perform translation
    if st.button("Translate"):
        # If the user uploads a file, translate it and return the same file type
        if uploaded_file_translator:
            with st.spinner("Translating..."):
                try:
                    translated_file = translate_uploaded_file(uploaded_file_translator, target_language)
                    st.success("Translated file is ready.")
                    st.download_button(
                        "Download Translated File",
                        data=translated_file["bytes"],
                        file_name=translated_file["filename"],
                        mime=translated_file["mime"],
                        key="download_translated_file",
                    )
                    if translated_file["preview"]:
                        st.text_area("Translated Preview:", translated_file["preview"], height=300)
                except Exception as e:
                    st.error(f"Error translating file: {e}")
        elif translation_input:
            with st.spinner("Translating..."):
                translated_text = translate_text(translation_input, target_language)
                st.success("**Translated Text:**")
                st.text_area("", translated_text, height=300)
        else:
            st.warning("Please enter text to translate or upload a PDF, DOCX, PPTX, XLSX, or TXT file.")

# ---------------------------
# Tab 6: Text to SQL
# ---------------------------
with tab6:
    st.subheader("Text to SQL")
    st.caption("Enter a natural-language request and generate an SQL statement.")

    # Text input for SQL query
    user_query = st.text_area("Enter your query:", "")

    if st.button("Convert to SQL"):
        if user_query:
            with st.spinner("Converting to SQL..."):
                sql_result = text_to_sql(user_query)
                if sql_result:
                    st.success("**SQL Statement:**")
                    st.code(sql_result, language='sql')
                else:
                    st.error("Failed to convert the query to SQL.")
        else:
            st.warning("Please enter a query.")



# ---------------------------
# Tab 7: Research Agent
# ---------------------------
with tab7:
    st.subheader("Research Agent")
    st.caption("Select stored sources, choose a mode, and run research on your question.")
    if st.session_state.pop("clear_research_question_input", False):
        st.session_state["research_question_input"] = ""

    source_action_message = st.session_state.pop("source_action_message", "")
    source_action_status = st.session_state.pop("source_action_status", "info")
    if source_action_message:
        if source_action_status == "success":
            st.success(source_action_message)
        elif source_action_status == "error":
            st.error(source_action_message)
        else:
            st.info(source_action_message)

    available_sources = _available_research_sources()
    source_options = {entry["source_id"]: entry for entry in available_sources}

    with st.expander(f"Manage Sources ({len(available_sources)})", expanded=False):
        manage_col, spacer_col = st.columns([1.2, 3], gap="large")
        with manage_col:
            if st.button("Refresh Source List", key="refresh_source_list"):
                st.rerun()

        if not available_sources:
            st.info("No sources are stored in Qdrant right now.")
        else:
            for entry in available_sources:
                source_id = entry["source_id"]
                row_col1, row_col2, row_col3 = st.columns([4.4, 1.2, 1], gap="medium")
                with row_col1:
                    st.markdown(
                        f"**{entry.get('label', 'Untitled source')}**  \n"
                        f"`{entry.get('type', 'source')}`  `...{source_id[-12:]}`"
                    )
                with row_col2:
                    st.caption(f"{int(entry.get('chunk_count', 0) or 0)} chunks")
                with row_col3:
                    if st.button("Remove", key=f"remove_source_{source_id}"):
                        ok, message = _delete_source_from_qdrant(source_id)
                        st.session_state["source_action_message"] = (
                            f"{_source_display_label(entry)}: {message}"
                        )
                        st.session_state["source_action_status"] = "success" if ok else "error"
                        st.rerun()

    if not source_options:
        st.info(
            "No stored sources were found in Qdrant yet. "
            "To use Research Agent, first index at least one document, website, or media transcript."
        )
    else:
        selected_source_ids = st.multiselect(
            "Select sources for research:",
            options=list(source_options.keys()),
            default=list(source_options.keys()),
            format_func=lambda source_id: _source_display_label(source_options[source_id]),
            key="research_source_selector",
        )
        research_mode_label = st.selectbox(
            "Research mode:",
            options=[
                "LangGraph Research",
                "CrewAI Deep Research",
            ],
            key="research_mode_selector",
        )
        research_steps = st.slider(
            "Research depth (sub-questions)",
            min_value=2,
            max_value=6,
            value=min(RESEARCH_MAX_STEPS, 4),
            key="research_depth",
        )
        research_question = st.text_area(
            "Research question:",
            placeholder="Compare the uploaded sources, find risks, summarize themes, or answer a deeper question.",
            key="research_question_input",
        ).strip()

        if st.button("Run Research Agent", key="run_research_agent"):
            if not research_question:
                st.warning("Please enter a research question.")
            elif not selected_source_ids:
                st.warning("Please select at least one indexed source.")
            else:
                selected_entries = [source_options[source_id] for source_id in selected_source_ids]
                research_mode = "crewai" if research_mode_label == "CrewAI Deep Research" else "langgraph"
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with st.chat_message("user"):
                    st.write(f"{research_question} ({timestamp})")

                with st.spinner("Running research..."):
                    research_result = _run_agentic_research(
                        research_question,
                        selected_entries,
                        max_steps=research_steps,
                        mode=research_mode,
                    )
                    with st.chat_message("assistant"):
                        st.markdown(research_result["answer"])
                        if research_result.get("citations"):
                            _render_citations(research_result["citations"], title="Research sources")
                        if research_result.get("trace"):
                            _render_research_trace(research_result["trace"])

                st.session_state["research_history"].append(
                    {
                        "user": research_question,
                        "bot": research_result["answer"],
                        "timestamp": timestamp,
                        "citations": research_result.get("citations", []),
                        "research_trace": research_result.get("trace", []),
                    }
                )
                st.session_state["clear_research_question_input"] = True
                st.rerun()

        if st.session_state["research_history"]:
            render_chat_history(st.session_state["research_history"])
