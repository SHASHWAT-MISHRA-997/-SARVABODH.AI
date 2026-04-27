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
import wave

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

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
ollama_client = ollama.Client(host=OLLAMA_HOST)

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


def _resolve_ollama_model():
    available_models = _available_ollama_models()
    if not available_models:
        return OLLAMA_MODEL
    if OLLAMA_MODEL in available_models:
        return OLLAMA_MODEL

    preferred_models = [
        "gemma3:4b",
        "gemma2:2b",
        "gemma:2b",
    ]
    for model_name in preferred_models:
        if model_name in available_models:
            return model_name
    return available_models[0]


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
try:
    # moviepy 1.x uses moviepy.editor, while newer versions can expose at top-level.
    VideoFileClip = importlib.import_module("moviepy.editor").VideoFileClip
except Exception:
    VideoFileClip = importlib.import_module("moviepy").VideoFileClip
from deep_translator import GoogleTranslator
import pptx
from bs4 import BeautifulSoup
import datetime
import speech_recognition as sr
import spacy
from gtts import gTTS
import threading
try:
    from transformers import pipeline as hf_pipeline
except Exception:
    hf_pipeline = None
import base64
import shutil
import subprocess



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
When the answer contains steps, options, bullets, comparisons, or numbered points, format them as proper Markdown lists with one item per line.
Do not collapse lists into a paragraph.
Use short paragraphs for prose answers.
Keep answers clear, structured, and visually easy to scan.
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

# Load SpaCy English model
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    # spaCy is optional in this app and should not block deployment startup.
    nlp = None

# Initialize sentiment and emotion analysis lazily to keep startup lightweight.
sentiment_pipeline = None
emotion_pipeline = None


def _get_sentiment_pipeline():
    global sentiment_pipeline
    if sentiment_pipeline is None:
        if hf_pipeline is None:
            sentiment_pipeline = False
            return None
        try:
            sentiment_pipeline = hf_pipeline("sentiment-analysis")
        except Exception:
            sentiment_pipeline = False
    return sentiment_pipeline if sentiment_pipeline is not False else None


def _get_emotion_pipeline():
    global emotion_pipeline
    if emotion_pipeline is None:
        if hf_pipeline is None:
            emotion_pipeline = False
            return None
        try:
            emotion_pipeline = hf_pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                return_all_scores=True,
            )
        except Exception:
            emotion_pipeline = False
    return emotion_pipeline if emotion_pipeline is not False else None

# Initialize speech recognition and text-to-speech
recognizer = sr.Recognizer()
#engine = pyttsx3.init() 

def gemma_chatbot(user_input, context="", input_language_hint=None):
    context = _truncate_context(context)
    response_style_prompt = _response_style_prompt_for(user_input, input_language_hint=input_language_hint)
    prompt_body = f"Context: {context}\n\nUser: {user_input}" if context else f"User: {user_input}"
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

# Function to extract text from uploaded PDFs
def extract_pdf_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            reader_pdf = PdfReader(uploaded_file)
            for page in reader_pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

# Function to extract text from uploaded Word files
def extract_word_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            doc = Document(uploaded_file)
            for para in doc.paragraphs:
                text += para.text + "\n"
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

# Function to extract text from uploaded PPTX files
def extract_pptx_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            prs = pptx.Presentation(uploaded_file)
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text += shape.text + "\n"
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

# Function to extract text from uploaded Excel files
def extract_excel_text(uploaded_files):
    text = ""
    for uploaded_file in uploaded_files:
        try:
            df = pd.read_excel(uploaded_file)
            text += df.to_string() + "\n"
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

# Function to extract text from a website URL
def extract_website_text(url):
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'html.parser')
        # Remove script and style elements
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()
        text = ' '.join(soup.stripped_strings)
        return text
    except Exception as e:
        st.error(f"Error fetching {url}: {e}")
        return ""

# Function to extract audio from video and save it as a file
def extract_audio_from_video(video_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video_file:
        tmp_video_file.write(video_file.read())
        tmp_video_file_path = tmp_video_file.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".aac") as tmp_audio_file:
        audio_file_path = tmp_audio_file.name

    video = None
    try:
        video = VideoFileClip(tmp_video_file_path)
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

# Function to translate text to a target language
def translate_text(text, dest_language):
    try:
        translated = GoogleTranslator(source='auto', target=dest_language).translate(text)
        return translated
    except Exception as e:
        st.error(f"Error translating text: {e}")
        return ""

# Function to listen to user input via microphone
def get_microphone():
    try:
        return sr.Microphone(), ""
    except OSError as e:
        return None, str(e)
    except Exception as e:
        return None, f"Microphone support is unavailable: {e}"


def get_microphone_error():
    _, microphone_error = get_microphone()
    return microphone_error


def listen_to_user():
    recognizer = sr.Recognizer()
    microphone, mic_error = get_microphone()
    if mic_error:
        st.warning(f"Voice input is unavailable right now. {mic_error}")
        return None

    with microphone as source:
        st.info("Listening... 🎤")
        try:
            audio = recognizer.listen(source, timeout=5)  # Wait for user to speak
            user_input = recognizer.recognize_google(audio)
            st.success("Audio recognized successfully! 🎉")
            return user_input
        except sr.WaitTimeoutError:
            st.error("Listening timed out while waiting for phrase to start.")
            return None
        except sr.UnknownValueError:
            st.error("Could not understand audio, please try again.")
            return None
        except sr.RequestError as e:
            st.error(f"Could not request results from Google Speech Recognition service; {e}")
            return None
        except Exception as e:
            st.error(f"An error occurred: {e}")
            return None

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


# Function to generate podcast audio from text
def generate_podcast_from_text(text):
    try:
        tts = gTTS(text)
        podcast_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name
        tts.save(podcast_path)
        return podcast_path
    except Exception as e:
        st.error(f"Error generating podcast: {e}")
        return None


# Function to extract text from uploaded audio files
def transcribe_audio(uploaded_audio):
    recognizer = sr.Recognizer()
    audio_bytes = uploaded_audio.getvalue() if hasattr(uploaded_audio, "getvalue") else uploaded_audio.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio_file:
        tmp_audio_file.write(audio_bytes)
        audio_path = tmp_audio_file.name

    try:
        with sr.AudioFile(audio_path) as source:
            audio = recognizer.record(source)
            text = recognizer.recognize_google(audio)
            return text
    except sr.UnknownValueError:
        st.error("Could not understand the audio.")
        return ""
    except sr.RequestError as e:
        st.error(f"Error with the speech recognition service: {e}")
        return ""
    except Exception as e:
        st.error(f"An error occurred: {e}")
        return ""
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


# Function to analyze sentiment of text
def analyze_sentiment(text):
    sentiment_model = _get_sentiment_pipeline()
    if sentiment_model is None:
        return [{"label": "unavailable", "score": 0.0}]
    try:
        result = sentiment_model(text)
        return result
    except Exception as e:
        st.error(f"Error analyzing sentiment: {e}")

# Function to analyze emotions in text
def analyze_emotions(text):
    emotion_model = _get_emotion_pipeline()
    if emotion_model is None:
        return [{"label": "unavailable", "score": 0.0}]
    try:
        result = emotion_model(text)
        return result
    except Exception as e:
        st.error(f"Error analyzing emotions: {e}")


# Function to recognize speech using the microphone
def recognize_speech():
    recognizer = sr.Recognizer()
    microphone, mic_error = get_microphone()
    if mic_error:
        st.warning(f"Voice input is unavailable right now. {mic_error}")
        return None

    with microphone as source:
        st.info("Listening for voice command... 🎤")
        try:
            audio = recognizer.listen(source, timeout=5)
            user_command = recognizer.recognize_google(audio)
            return user_command
        except sr.WaitTimeoutError:
            st.error("Listening timed out while waiting for speech. Please try again.")
            return None
        except sr.UnknownValueError:
            st.error("Could not understand the audio. Please try again.")
            return None
        except sr.RequestError as e:
            st.error(f"Error with the speech recognition service: {e}")
            return None
        except OSError as e:
            st.error(f"Microphone is not available or permission is blocked: {e}")
            return None
        except Exception as e:
            st.error(f"Unexpected audio error: {e}")
            return None


def _normalize_markdown_response(text):
    formatted = (text or "").replace("\r\n", "\n").strip()
    formatted = re.sub(r'(?<!\n)(\d+\.\s)', r'\n\1', formatted)
    formatted = re.sub(r'(?<!\n)([-*]\s)', r'\n\1', formatted)
    formatted = re.sub(r'\n{3,}', '\n\n', formatted)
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
                .replace(/SARVABODH\.AI/gi, "Sarvabodh AI")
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

def stream_markdown_response(response_stream):
    placeholder = st.empty()
    response_text = ""
    for chunk in response_stream:
        response_text += chunk
        placeholder.markdown(_normalize_markdown_response(response_text) + " |")

    final_text = _normalize_markdown_response(response_text)
    placeholder.markdown(final_text)
    return final_text


def handle_main_chat_turn(user_message, input_language_hint=None):
    prompt = (user_message or "").strip()
    if not prompt:
        st.warning("Please enter or record a message.")
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with st.chat_message("user"):
        st.write(f"{prompt} ({timestamp})")

    with st.spinner("Thinking..."):
        response_stream = gemma_chatbot(prompt, input_language_hint=input_language_hint)
        with st.chat_message("assistant"):
            bot_response = stream_markdown_response(response_stream)

    st.session_state["history"].append({
        "user": prompt,
        "bot": bot_response,
        "timestamp": timestamp
    })

    if st.session_state.get("ai_voice_enabled", True):
        queue_ai_speech(bot_response, user_prompt=prompt)


def handle_contextual_chat_turn(user_message, context, history_key):
    prompt = (user_message or "").strip()
    if not prompt:
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with st.chat_message("user"):
        st.write(f"{prompt} ({timestamp})")

    with st.spinner("Thinking..."):
        response_stream = gemma_chatbot(prompt, context=context)
        with st.chat_message("assistant"):
            bot_response = stream_markdown_response(response_stream)

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    st.session_state[history_key].append({
        "user": prompt,
        "bot": bot_response,
        "timestamp": timestamp
    })

    if st.session_state.get("ai_voice_enabled", True):
        queue_ai_speech(bot_response, user_prompt=prompt)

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
if 'last_document_question' not in st.session_state:
    st.session_state['last_document_question'] = ""
if 'last_website_question' not in st.session_state:
    st.session_state['last_website_question'] = ""
if 'last_video_question' not in st.session_state:
    st.session_state['last_video_question'] = ""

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

# Modern clean styling with responsive layout and a clearer media background
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    text-rendering: optimizeLegibility;
}
body {
    overflow-x: hidden;
}
.stApp {
    font-family: 'Inter', sans-serif;
    background: #07111d;
    overflow-x: hidden;
}
[data-testid="stAppViewContainer"] > .main {
    position: relative;
    background-color: #07111d;
    overflow-x: hidden;
    min-height: 100vh;
}
[data-testid="stAppViewContainer"] > .main::before {
    content: none;
}
[data-testid="stAppViewContainer"] > .main .app-right-panel-bg {
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
}
[data-testid="stAppViewContainer"] > .main .app-right-panel-bg::after {
    content: "";
    position: absolute;
    inset: 0;
    background:
        radial-gradient(circle at 18% 18%, rgba(10, 18, 34, 0.18) 0%, rgba(10, 18, 34, 0.02) 24%, transparent 42%),
        linear-gradient(180deg, rgba(5, 10, 22, 0.22) 0%, rgba(6, 12, 22, 0.34) 100%);
}
[data-testid="stAppViewContainer"] > .main .app-right-panel-bg img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center center;
    filter: saturate(1.03) contrast(1.02);
}
[data-testid="stAppViewContainer"] > .main .block-container {
    position: relative;
    z-index: 1;
    min-height: 100vh;
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    padding-left: 1.25rem;
    padding-right: 1.25rem;
    background: linear-gradient(180deg, rgba(7, 12, 22, 0.12) 0%, rgba(7, 12, 22, 0.18) 100%);
    backdrop-filter: blur(9px);
    -webkit-backdrop-filter: blur(9px);
}
[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stToolbar"] {
    right: 1rem;
}
[data-testid="stSidebar"][aria-expanded="true"] {
    background: linear-gradient(180deg, rgba(7, 12, 22, 0.92) 0%, rgba(9, 16, 30, 0.88) 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"][aria-expanded="false"] {
    min-width: 3.5rem !important;
    max-width: 3.5rem !important;
    background: rgba(7, 12, 22, 0.94) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebarContent"] {
    padding-top: 0.8rem;
}
.stChatMessage {
    border-radius: 18px;
    padding: 16px 18px;
    margin-bottom: 16px;
    box-shadow: 0 18px 34px rgba(0, 0, 0, 0.34);
    animation: slideIn 0.5s ease-out;
    transition: box-shadow 0.3s ease, transform 0.3s ease;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background: linear-gradient(180deg, rgba(6, 12, 22, 0.74) 0%, rgba(10, 18, 32, 0.68) 100%) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
}
.stChatMessage:hover {
    transform: translateY(-3px);
    box-shadow: 0 24px 46px rgba(73, 139, 255, 0.20), 0 0 24px rgba(90, 155, 255, 0.10);
}
.stChatMessage::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.01) 42%, rgba(110,170,255,0.08));
    pointer-events: none;
}
@keyframes slideIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.stButton>button {
    background: linear-gradient(180deg, rgba(107, 168, 255, 0.95) 0%, rgba(70, 135, 255, 0.95) 100%);
    color: white !important;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 10px;
    box-shadow: 0 8px 20px rgba(45, 109, 255, 0.25);
    transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
    font-weight: 600;
}
.stButton>button:hover {
    transform: translateY(-2px);
    filter: brightness(1.08);
    box-shadow: 0 16px 30px rgba(77, 145, 255, 0.36);
}
.stButton>button::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background: linear-gradient(120deg, rgba(255,255,255,0.12), rgba(255,255,255,0.02) 42%, rgba(127,194,255,0.14));
    opacity: 0;
    transition: opacity 0.25s ease;
}
.stButton>button:hover::before {
    opacity: 1;
}

/* Circular glowing image hover */
img {
    border-radius: 12px;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
img:hover {
    transform: scale(1.01);
    box-shadow: 0 0 20px rgba(73, 139, 255, 0.28);
}
[data-testid="stSidebar"] img:hover {
    transform: none;
    box-shadow: none;
}
[data-testid="stAppViewContainer"] > .main h1,
[data-testid="stAppViewContainer"] > .main h2,
[data-testid="stAppViewContainer"] > .main h3,
[data-testid="stAppViewContainer"] > .main p,
[data-testid="stAppViewContainer"] > .main li,
[data-testid="stAppViewContainer"] > .main label,
[data-testid="stAppViewContainer"] > .main span,
[data-testid="stAppViewContainer"] > .main .stMarkdown,
[data-testid="stAppViewContainer"] > .main .stTextInput,
[data-testid="stAppViewContainer"] > .main .stTextArea {
    color: #ffffff !important;
    text-shadow:
        0 2px 3px rgba(0, 0, 0, 1),
        0 6px 18px rgba(0, 0, 0, 0.96);
}
[data-testid="stAppViewContainer"] > .main h1,
[data-testid="stAppViewContainer"] > .main h2,
[data-testid="stAppViewContainer"] > .main h3 {
    font-weight: 800;
    letter-spacing: 0;
}
[data-testid="stAppViewContainer"] > .main h1 {
    font-size: clamp(2.35rem, 4vw, 4.2rem);
    line-height: 1.04;
}
[data-testid="stAppViewContainer"] > .main p,
[data-testid="stAppViewContainer"] > .main li,
[data-testid="stAppViewContainer"] > .main label,
[data-testid="stAppViewContainer"] > .main span,
[data-testid="stAppViewContainer"] > .main .stMarkdown {
    font-weight: 650;
    line-height: 1.72;
    letter-spacing: 0;
}
[data-testid="stAppViewContainer"] > .main strong,
[data-testid="stAppViewContainer"] > .main b {
    color: #ffffff !important;
    font-weight: 800 !important;
}
[data-testid="stAppViewContainer"] > .main .stMarkdown p,
[data-testid="stAppViewContainer"] > .main .stMarkdown li,
[data-testid="stAppViewContainer"] > .main .stMarkdown div,
[data-testid="stAppViewContainer"] > .main [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] > .main [data-testid="stMarkdownContainer"] li {
    color: #ffffff !important;
    font-size: 1.04rem !important;
    line-height: 1.76 !important;
    text-shadow:
        0 2px 3px rgba(0, 0, 0, 1),
        0 6px 18px rgba(0, 0, 0, 0.96) !important;
}
[data-testid="stAppViewContainer"] > .main .stChatMessage [data-testid="stMarkdownContainer"],
[data-testid="stAppViewContainer"] > .main .stChatMessage p,
[data-testid="stAppViewContainer"] > .main .stChatMessage li,
[data-testid="stAppViewContainer"] > .main .stChatMessage span {
    color: #ffffff !important;
    font-size: 1.05rem !important;
    font-weight: 650 !important;
    line-height: 1.78 !important;
    text-shadow:
        0 2px 3px rgba(0, 0, 0, 1),
        0 8px 20px rgba(0, 0, 0, 0.98) !important;
}
[data-testid="stAppViewContainer"] > .main [data-baseweb="input"] > div,
[data-testid="stAppViewContainer"] > .main [data-baseweb="textarea"] > div {
    background: linear-gradient(180deg, rgba(7, 12, 22, 0.86) 0%, rgba(10, 18, 32, 0.82) 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    border-radius: 16px !important;
    box-shadow: 0 14px 30px rgba(0, 0, 0, 0.28);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}
[data-testid="stAppViewContainer"] > .main [data-baseweb="input"] input,
[data-testid="stAppViewContainer"] > .main [data-baseweb="textarea"] textarea {
    color: #ffffff !important;
    font-weight: 600 !important;
}
[data-testid="stAppViewContainer"] > .main input::placeholder,
[data-testid="stAppViewContainer"] > .main textarea::placeholder {
    color: rgba(255, 255, 255, 0.94) !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.5rem;
    overflow: visible !important;
    flex-wrap: wrap !important;
    padding-bottom: 0.5rem;
}
[data-testid="stTabs"] button[data-baseweb="tab"] {
    flex: 0 0 auto !important;
    min-height: 46px;
    padding: 0.52rem 0.95rem;
    border-radius: 999px;
    background: linear-gradient(180deg, rgba(8, 14, 26, 0.72) 0%, rgba(12, 20, 36, 0.64) 100%);
    border: 1px solid rgba(255, 255, 255, 0.18);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 10px 22px rgba(0, 0, 0, 0.20);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}
[data-testid="stTabs"] button[data-baseweb="tab"] > div {
    font-size: 0.96rem;
    font-weight: 700;
    color: #ffffff !important;
    white-space: normal;
    line-height: 1.25;
    text-align: center;
    text-shadow:
        0 2px 3px rgba(0, 0, 0, 1),
        0 6px 16px rgba(0, 0, 0, 0.92);
}
[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(180deg, rgba(109, 168, 255, 0.40) 0%, rgba(83, 132, 246, 0.30) 100%);
    border-color: rgba(173, 209, 255, 0.82);
    box-shadow: 0 16px 34px rgba(73, 139, 255, 0.34), 0 0 26px rgba(73, 139, 255, 0.20);
}
[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 16px 30px rgba(0, 0, 0, 0.24), 0 0 20px rgba(110, 170, 255, 0.18);
    border-color: rgba(190, 220, 255, 0.30);
}
[data-baseweb="switch"] > div {
    background: linear-gradient(180deg, rgba(10, 18, 32, 0.86) 0%, rgba(12, 20, 36, 0.72) 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 10px 24px rgba(0, 0, 0, 0.22);
}
[data-baseweb="switch"] [aria-checked="true"],
button[role="switch"][aria-checked="true"] {
    background: linear-gradient(180deg, rgba(128, 182, 255, 0.98) 0%, rgba(86, 133, 255, 0.96) 100%) !important;
    border-color: rgba(155, 196, 255, 0.62) !important;
    box-shadow: 0 12px 28px rgba(73, 139, 255, 0.34) !important;
}
[data-testid="stAppViewContainer"] > .main hr {
    border-color: rgba(255, 255, 255, 0.18) !important;
}
.stRadio > div {
    gap: 0.8rem;
}
.stMarkdown ul, .stMarkdown ol {
    padding-left: 1.2rem;
}
.stMarkdown li + li {
    margin-top: 0.35rem;
}
@media (min-width: 901px) {
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        display: flex !important;
    }
}
@media (min-width: 641px) and (max-width: 900px) {
    [data-testid="stAppViewContainer"] > .main .app-right-panel-bg img {
        object-position: center center;
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        display: grid !important;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        width: 100%;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"] {
        width: 100%;
        min-width: 0;
    }
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
}
@media (max-width: 640px) {
    [data-testid="stAppViewContainer"] > .main .app-right-panel-bg img {
        object-position: 58% center;
    }
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding-top: 1rem;
        padding-left: 0.75rem;
        padding-right: 0.75rem;
        background: linear-gradient(180deg, rgba(7, 12, 22, 0.08) 0%, rgba(7, 12, 22, 0.12) 100%);
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        width: 100%;
        gap: 0.55rem;
        align-items: stretch;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"] {
        width: 100%;
        min-width: 0;
        min-height: 52px;
        padding: 0.55rem 0.7rem;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"] > div {
        font-size: 0.82rem;
    }
    .stChatMessage {
        padding: 12px;
        border-radius: 12px;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    [data-testid="stSidebar"][aria-expanded="true"] {
        min-width: min(82vw, 320px) !important;
        max-width: min(82vw, 320px) !important;
    }
    [data-testid="stSidebar"][aria-expanded="false"] {
        min-width: 2.8rem !important;
        max-width: 2.8rem !important;
    }
    [data-testid="stSidebarContent"] {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }
    [data-testid="stAppViewContainer"] > .main h1 {
        font-size: 2.35rem !important;
    }
    .stButton > button {
        width: 100%;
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
    st.markdown(f"""
        <div class="sidebar-brand-shell">
            <div class="sidebar-brand-logo-wrap">
                <div class="sidebar-brand-light sidebar-brand-light-a"></div>
                <div class="sidebar-brand-light sidebar-brand-light-b"></div>
                <div class="sidebar-brand-lightning"></div>
                <img class="sidebar-brand-logo" src="data:image/png;base64,{BRAND_LOGO_B64}" alt="SARVABODH.AI logo" />
            </div>
            <div class="sidebar-brand-title">SARVABODH.AI</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <style>
        .sidebar-brand-shell {
            display: grid;
            gap: 0.9rem;
            margin-bottom: 0.4rem;
        }
        .sidebar-brand-logo-wrap {
            position: relative;
            display: grid;
            place-items: center;
            border-radius: 18px;
            padding: 0.7rem;
            overflow: hidden;
            background: linear-gradient(180deg, rgba(6, 12, 24, 0.78) 0%, rgba(10, 18, 34, 0.68) 100%);
            border: 1px solid rgba(160, 215, 255, 0.22);
            box-shadow:
                0 16px 32px rgba(0,0,0,0.28),
                0 0 26px rgba(74, 183, 255, 0.14),
                0 0 46px rgba(173, 96, 255, 0.12),
                inset 0 1px 0 rgba(255,255,255,0.08);
        }
        .sidebar-brand-logo {
            position: relative;
            z-index: 3;
            width: 100%;
            max-width: 280px;
            border-radius: 16px;
            animation: brandPulse 4.2s ease-in-out infinite, brandMiniBlink 7.5s ease-in-out infinite;
            filter: drop-shadow(0 0 8px rgba(94, 180, 255, 0.42))
                    drop-shadow(0 0 18px rgba(176, 96, 255, 0.28));
        }
        .sidebar-brand-light {
            position: absolute;
            inset: auto;
            width: 9rem;
            height: 9rem;
            border-radius: 999px;
            filter: blur(34px);
            opacity: 0.44;
            z-index: 1;
            animation: brandFloat 5.6s ease-in-out infinite;
        }
        .sidebar-brand-light-a {
            top: -0.8rem;
            left: -1.2rem;
            background: radial-gradient(circle, rgba(68, 214, 255, 0.92) 0%, rgba(68, 214, 255, 0.06) 68%, transparent 100%);
        }
        .sidebar-brand-light-b {
            right: -1.1rem;
            bottom: -1rem;
            background: radial-gradient(circle, rgba(191, 83, 255, 0.88) 0%, rgba(191, 83, 255, 0.08) 68%, transparent 100%);
            animation-delay: 1.6s;
        }
        .sidebar-brand-lightning {
            position: absolute;
            inset: 0;
            z-index: 2;
            background:
                linear-gradient(118deg, transparent 0%, rgba(255,255,255,0.02) 34%, rgba(120, 216, 255, 0.30) 47%, rgba(215, 122, 255, 0.22) 54%, transparent 68%),
                radial-gradient(circle at 52% 18%, rgba(255,255,255,0.20) 0%, transparent 28%);
            mix-blend-mode: screen;
            animation: brandLightning 5.8s ease-in-out infinite;
        }
        .sidebar-brand-title {
            position: relative;
            font-size: 2rem;
            font-weight: 900;
            line-height: 1.02;
            letter-spacing: 0;
            color: #ffffff;
            text-align: left;
            text-shadow:
                0 0 10px rgba(92, 177, 255, 0.52),
                0 0 24px rgba(173, 104, 255, 0.32),
                0 3px 10px rgba(0, 0, 0, 0.86);
            animation: brandBlink 4.8s ease-in-out infinite;
        }
        .sidebar-brand-title::after {
            content: "";
            position: absolute;
            left: 0;
            bottom: -0.22rem;
            width: 74%;
            height: 2px;
            border-radius: 999px;
            background: linear-gradient(90deg, rgba(88, 214, 255, 0.95), rgba(184, 95, 255, 0.72), transparent);
            box-shadow:
                0 0 10px rgba(88, 214, 255, 0.42),
                0 0 18px rgba(184, 95, 255, 0.26);
        }
        @keyframes brandPulse {
            0%, 100% { transform: scale(1); filter: drop-shadow(0 0 8px rgba(94, 180, 255, 0.42)) drop-shadow(0 0 18px rgba(176, 96, 255, 0.28)); }
            48% { transform: scale(1.016); filter: drop-shadow(0 0 14px rgba(94, 180, 255, 0.58)) drop-shadow(0 0 30px rgba(176, 96, 255, 0.38)); }
        }
        @keyframes brandFloat {
            0%, 100% { transform: translate3d(0, 0, 0); opacity: 0.28; }
            50% { transform: translate3d(8px, -6px, 0); opacity: 0.4; }
        }
        @keyframes brandLightning {
            0%, 100% { opacity: 0.24; }
            8% { opacity: 0.34; }
            10% { opacity: 0.68; }
            10.8% { opacity: 0.26; }
            46% { opacity: 0.24; }
            47.2% { opacity: 0.58; }
            48% { opacity: 0.28; }
            62% { opacity: 0.20; }
            63.4% { opacity: 0.52; }
            64.1% { opacity: 0.22; }
        }
        @keyframes brandBlink {
            0%, 100% { opacity: 1; }
            48.5% { opacity: 1; }
            49.2% { opacity: 0.92; }
            50% { opacity: 1; }
            84.6% { opacity: 1; }
            85.1% { opacity: 0.94; }
            85.8% { opacity: 1; }
        }
        @keyframes brandMiniBlink {
            0%, 100% { opacity: 1; }
            29.2% { opacity: 1; }
            29.8% { opacity: 0.96; }
            30.4% { opacity: 1; }
        }
        [data-testid="stSidebar"] * {
            text-shadow:
                0 2px 4px rgba(0, 0, 0, 0.96),
                0 4px 12px rgba(0, 0, 0, 0.82);
        }
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] .stMarkdown h1,
        [data-testid="stSidebar"] .stMarkdown h2,
        [data-testid="stSidebar"] .stMarkdown h3,
        [data-testid="stSidebar"] .stMarkdown li,
        [data-testid="stSidebar"] label {
            color: #ffffff !important;
            font-weight: 600 !important;
        }
        </style>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<p style='text-align: center; color: #007bff; font-weight: bold; text-shadow: 0 0 5px #00d2ff;'>Created by <a href='https://www.linkedin.com/in/sm980/' target='_blank' style='color: #ff007f;'>SHASHWAT MISHRA <img src='https://cdn-icons-png.flaticon.com/512/174/174857.png' width='16' style='vertical-align: middle; margin-bottom: 2px;'/></a></p>", unsafe_allow_html=True)
    st.markdown("""
    <div style="display:grid; gap:14px; color:#ecf0f1;">
        <div style="padding:14px 16px; border:1px solid rgba(255,255,255,0.10); border-radius:10px; background:rgba(255,255,255,0.05);">
            <div style="font-size:13px; text-transform:uppercase; letter-spacing:0.08em; color:#8bd3ff; margin-bottom:6px;">Workspace AI</div>
            <div style="font-size:15px; line-height:1.6;">
                A professional all-in-one assistant for conversation, document analysis, website review, media workflows, translation, and SQL generation.
            </div>
        </div>
        <div style="padding:14px 16px; border:1px solid rgba(255,255,255,0.10); border-radius:10px; background:rgba(255,255,255,0.04);">
            <div style="font-weight:700; margin-bottom:8px;">Core Features</div>
            <div style="display:grid; gap:8px; font-size:14px; line-height:1.5;">
                <div>AI chat with text and voice input.</div>
                <div>Smart document Q&amp;A for PDF, Word, PPTX, and Excel.</div>
                <div>Website content analysis from live URLs.</div>
                <div>Video workflows with extracted audio review.</div>
                <div>Translation and natural-language-to-SQL tools.</div>
            </div>
        </div>
        <div style="padding:14px 16px; border:1px solid rgba(255,255,255,0.10); border-radius:10px; background:rgba(255,255,255,0.04);">
            <div style="font-weight:700; margin-bottom:8px;">How To Use</div>
            <div style="display:grid; gap:8px; font-size:14px; line-height:1.5;">
                <div>1. Open the tab that matches your task.</div>
                <div>2. Ask directly in chat or attach source material for context.</div>
                <div>3. Review answers in a structured, professional format.</div>
                <div>4. Continue the conversation naturally across tasks.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Tabs for different functionalities
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Chat with AI Bot", "Chat with Documents", "Chat with Websites", 
     "Chat with Media", "AI Translator", "Text to SQL"]
)

# ---------------------------
# Tab 1: Chat with AI-BOT
# ---------------------------
with tab1:
    st.title("Chat with AI Bot")

    if st.session_state['history']:
        for chat in st.session_state['history']:
            with st.chat_message("user"):
                st.write(f"{chat['user']} ({chat['timestamp']})")
            with st.chat_message("assistant"):
                st.markdown(chat['bot'])

    st.markdown("---")

    toggle_col_left, toggle_col_right = st.columns([6, 1.2])
    with toggle_col_right:
        st.toggle("AI Voice", key="ai_voice_enabled")

    typed_prompt = st.chat_input("Message SARVABODH.AI")
    if typed_prompt:
        handle_main_chat_turn(typed_prompt)

    render_ai_speech()

# ---------------------------
# Tab 2: Chat with Documents
# ---------------------------
with tab2:
    st.header("Chat with Documents")

    st.markdown(""" 
    ### Upload Your Documents
    - Click on the **Browse files** button to upload PDF, Word, PPTX, or Excel documents.
    - After upload, ask questions directly in the input field and press **Enter**.
    """)

    uploaded_files = st.file_uploader("Upload Documents", type=["pdf", "docx", "pptx", "xlsx"], accept_multiple_files=True)

    if uploaded_files:
        text_content = ""
        with st.spinner("Processing documents..."):
            for uploaded_file in uploaded_files:
                if uploaded_file.name.endswith(".pdf"):
                    text_content += extract_pdf_text([uploaded_file])
                elif uploaded_file.name.endswith(".docx"):
                    text_content += extract_word_text([uploaded_file])
                elif uploaded_file.name.endswith(".pptx"):
                    text_content += extract_pptx_text([uploaded_file])
                elif uploaded_file.name.endswith(".xlsx"):
                    text_content += extract_excel_text([uploaded_file])

        if text_content:
            st.success("Documents processed successfully.")
            st.text_area("Extracted Text:", text_content, height=300)

            user_input_doc = st.text_input(
                "Ask questions about the document content:",
                placeholder="Type your question and press Enter...",
                key="document_question_input",
            ).strip()

            if user_input_doc and user_input_doc != st.session_state['last_document_question']:
                st.session_state['last_document_question'] = user_input_doc
                handle_contextual_chat_turn(user_input_doc, text_content, 'document_history')

            if st.session_state['document_history']:
                st.markdown("---")
                st.markdown("### Chat History")
                for chat in st.session_state['document_history']:
                    with st.chat_message("user"):
                        st.write(f"{chat['user']} ({chat['timestamp']})")
                    with st.chat_message("assistant"):
                        st.markdown(chat['bot'])

# ---------------------------
# Tab 3: Chat with Websites
# ---------------------------
with tab3:
    st.header("Chat with Websites")

    st.markdown(""" 
    ### Enter a Website URL
    - Paste the URL and fetch the page content.
    - Then ask questions directly in the input field and press **Enter**.
    """)

    url = st.text_input("Enter the website URL:", placeholder="https://example.com")

    if 'website_text' not in st.session_state:
        st.session_state['website_text'] = ""

    if st.button("Fetch Website Content", key="fetch_website"):
        if url:
            website_text = extract_website_text(url)
            if website_text:
                st.success("Website content fetched successfully.")
                st.session_state['website_text'] = website_text
            else:
                st.warning("Failed to fetch content from the URL. Please check the link and try again.")
        else:
            st.warning("Please enter a URL.")

    if st.session_state['website_text']:
        st.text_area("Website Content:", st.session_state['website_text'], height=300)
        user_input_web = st.text_input(
            "Ask questions about the website content:",
            placeholder="Type your question and press Enter...",
            key="website_question_input",
        ).strip()

        if user_input_web and user_input_web != st.session_state['last_website_question']:
            st.session_state['last_website_question'] = user_input_web
            handle_contextual_chat_turn(user_input_web, st.session_state['website_text'], 'website_history')

        if st.session_state['website_history']:
            st.markdown("---")
            st.markdown("### Chat History")
            for chat in st.session_state['website_history']:
                with st.chat_message("user"):
                    st.write(f"{chat['user']} ({chat['timestamp']})")
                with st.chat_message("assistant"):
                    st.markdown(chat['bot'])

# ---------------------------
# Tab 4: Chat with Media
# ---------------------------
with tab4:
    st.header("Chat with Media")

    st.markdown(""" 
    ### Chat with Video
    - Upload a video file.
    - Extracted audio will be shown for review.
    - Ask follow-up questions directly in the input field and press **Enter**.
    """)

    st.subheader("Chat with Video")
    uploaded_video = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov"])

    if uploaded_video:
        with st.spinner("Extracting audio..."):
            audio_file_path = extract_audio_from_video(uploaded_video)
            if audio_file_path:
                st.success("Audio extracted from video successfully.")
                st.audio(audio_file_path, format='audio/aac')
            else:
                st.warning("Could not extract audio from this video on the current system.")

        st.markdown("### Ask questions about the audio content from the video")
        user_input_video = st.text_input(
            "Your Question (Video):",
            placeholder="Type your question and press Enter...",
            key="video_question_input",
        ).strip()

        if user_input_video and user_input_video != st.session_state['last_video_question']:
            st.session_state['last_video_question'] = user_input_video
            st.warning("Audio transcription for video questions is not implemented yet.")

# ---------------------------
# Tab 5: AI Translator
# ---------------------------
with tab5:
    st.header("🌍 AI Translator")

    # Instructions
    st.markdown(""" 
    ### 🌍 Translate Your Text or Document
    - **Text Input**: Type or paste the text you want to translate.
    - **Document Upload**: Upload a PDF document to translate its content.
    - Select the target language and click **Translate**.
    """)

    # Text input for translation
    translation_input = st.text_area("Enter text to translate:", "")

    # File uploader for PDF documents
    uploaded_pdf_translator = st.file_uploader("Or upload a PDF document:", type=["pdf"])

    # Language selection
    languages = ["en", "hi", "es", "fr", "de", "bn", "ta", "te"]  # Add more languages as needed
    target_language = st.selectbox("Select target language:", languages)

    # Button to perform translation
    if st.button("Translate 🌐"):
        # If the user uploads a PDF, extract text from it
        if uploaded_pdf_translator:
            with st.spinner("Extracting text from PDF... 📄"):
                extracted_text = extract_pdf_text([uploaded_pdf_translator])  # Use your existing function
                translation_input = extracted_text  # Use the extracted text for translation

        # Perform translation if there's text to translate
        if translation_input:
            with st.spinner("Translating... 🌏"):
                translated_text = translate_text(translation_input, target_language)
                st.success("**Translated Text:**")
                st.text_area("", translated_text, height=300)
        else:
            st.warning("⚠️ Please enter text to translate or upload a document.")

# ---------------------------
# Tab 6: Text to SQL
# ---------------------------
with tab6:
    st.header("📊 Text to SQL")

    # Instructions
    st.markdown(""" 
    ### 🔄 Convert Natural Language to SQL
    - Enter your natural language query below to get the corresponding SQL statement.
    - **Example**: "Show me all users from the users table where age is greater than 30."
    """)

    # Text input for SQL query
    user_query = st.text_area("Enter your query:", "")

    if st.button("Convert to SQL 🛠️"):
        if user_query:
            with st.spinner("Converting to SQL... 🛠️"):
                sql_result = text_to_sql(user_query)
                if sql_result:
                    st.success("**SQL Statement:**")
                    st.code(sql_result, language='sql')
                else:
                    st.error("Failed to convert the query to SQL.")
        else:
            st.warning("⚠️ Please enter a query.")

