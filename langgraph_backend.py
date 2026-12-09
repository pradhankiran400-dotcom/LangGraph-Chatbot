import hashlib
import hmac
import io
import os
import sqlite3
import threading
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pypdf import PdfReader
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --- Environment & Model Setup ---

load_dotenv()


def get_groq_api_key() -> str | None:
    api_key = os.environ.get("GROQ_API_KEY")
    if api_key:
        return api_key
    try:
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=get_groq_api_key(),
    max_tokens=1024,
)


# --- State Definition ---

class ChatState(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]


# --- Database & Checkpointer Setup ---

conn = sqlite3.connect(
    database='chatbot.db',
    check_same_thread=False,
)
db_lock = threading.Lock()
checkpointer = SqliteSaver(conn=conn)

with db_lock:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_titles (
            thread_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            username TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS qa_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            source TEXT NOT NULL,
            content TEXT NOT NULL
        )
        """
    )
    # Migrate existing chat_titles table if username column is missing
    columns = [row[1] for row in conn.execute("PRAGMA table_info(chat_titles)").fetchall()]
    if 'username' not in columns:
        conn.execute("ALTER TABLE chat_titles ADD COLUMN username TEXT")
    conn.commit()


# --- Weather Tool ---

WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city name."""
    try:
        geo_res = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        )
        geo_res.raise_for_status()
        results = geo_res.json().get("results")
        if not results:
            return f"Could not find weather data for '{city}'."

        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        location_name = f"{place.get('name', city)}, {place.get('country', '')}".strip(", ")

        weather_res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
            },
            timeout=10,
        )
        weather_res.raise_for_status()
        current = weather_res.json().get("current", {})

        code = current.get("weather_code")
        condition = WEATHER_CODES.get(code, "Unknown")

        return (
            f"Weather in {location_name}: {condition}, "
            f"Temperature: {current.get('temperature_2m')}°C "
            f"(feels like {current.get('apparent_temperature')}°C), "
            f"Humidity: {current.get('relative_humidity_2m')}%, "
            f"Wind: {current.get('wind_speed_10m')} km/h."
        )
    except requests.RequestException as e:
        return f"Weather API request failed: {e}"


# --- RAG Helpers & Tool ---

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def extract_text_from_file(filename: str, file_bytes: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return file_bytes.decode("utf-8", errors="ignore")


def save_document_chunks(thread_id: str, filename: str, file_bytes: bytes) -> int:
    text = extract_text_from_file(filename, file_bytes)
    chunks = chunk_text(text)
    if not chunks:
        return 0

    with db_lock:
        for chunk in chunks:
            conn.execute(
                "INSERT INTO rag_chunks (thread_id, source, content) VALUES (?, ?, ?)",
                (thread_id, filename, chunk),
            )
        conn.commit()
    return len(chunks)


def get_thread_documents(thread_id: str) -> list[str]:
    with db_lock:
        rows = conn.execute(
            "SELECT DISTINCT source FROM rag_chunks WHERE thread_id = ?",
            (thread_id,),
        ).fetchall()
    return [row[0] for row in rows]


def clear_thread_documents(thread_id: str):
    with db_lock:
        conn.execute("DELETE FROM rag_chunks WHERE thread_id = ?", (thread_id,))
        conn.commit()


def retrieve_relevant_chunks(thread_id: str, query: str, top_k: int = 4) -> str:
    if not thread_id:
        return ""

    with db_lock:
        rows = conn.execute(
            "SELECT source, content FROM rag_chunks WHERE thread_id = ?",
            (thread_id,),
        ).fetchall()

    if not rows:
        return ""

    chunks = [row[1] for row in rows]
    try:
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
        ).fit_transform([query] + chunks)
        similarities = cosine_similarity(vectorizer[0:1], vectorizer[1:]).flatten()
        top_indices = similarities.argsort()[::-1][:top_k]
    except ValueError:
        top_indices = range(min(top_k, len(rows)))

    results = []
    for idx in top_indices:
        source, content = rows[int(idx)]
        results.append(f"[{source}]\n{content}")

    return "\n\n---\n\n".join(results)


@tool
def search_documents(query: str, config: RunnableConfig) -> str:
    """Search uploaded documents in the current chat for relevant information."""
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return "No active chat thread found."

    results = retrieve_relevant_chunks(thread_id, query, top_k=4)
    if not results:
        return "No documents have been uploaded to this chat yet."
    return results


tools = [get_weather, search_documents]
model_with_tools = model.bind_tools(tools)


# --- Cross-Thread History & Graph Nodes ---

def get_cross_thread_history(current_thread_id: str | None, limit: int = 10) -> str:
    seen_threads = set()
    history_lines = []

    for checkpoint in checkpointer.list(None):
        tid = checkpoint.config.get("configurable", {}).get("thread_id")
        if not tid or tid == current_thread_id or tid in seen_threads:
            continue

        seen_threads.add(tid)
        msgs = checkpoint.checkpoint.get("channel_values", {}).get("message", [])
        for msg in msgs[-4:]:
            if isinstance(msg, HumanMessage):
                history_lines.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage) and msg.content:
                history_lines.append(f"Assistant: {msg.content}")

        if len(history_lines) >= limit:
            break

    return "\n".join(history_lines[-limit:])


def chat_node(state: ChatState, config: RunnableConfig):
    current_thread_id = config.get("configurable", {}).get("thread_id")
    messages = list(state['message'])
    system_parts = []

    # Prepend recent messages from other threads for cross-thread context
    cross_history = get_cross_thread_history(current_thread_id)
    if cross_history:
        system_parts.append(
            "Here is recent conversation history from the user's other chat threads "
            "for additional context:\n\n"
            f"{cross_history}"
        )

    # Automatically include relevant chunks from uploaded RAG documents
    attached_docs = get_thread_documents(current_thread_id) if current_thread_id else []
    if attached_docs:
        latest_query = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                latest_query = msg.content
                break

        doc_context = retrieve_relevant_chunks(current_thread_id, latest_query, top_k=4)
        if doc_context:
            system_parts.append(
                f"The user has uploaded these documents to this chat: {', '.join(attached_docs)}.\n"
                "Use the following relevant excerpts to answer the user's question "
                "(and you may also call `search_documents` for more details):\n\n"
                f"{doc_context}"
            )

    if system_parts:
        messages = [SystemMessage(content="\n\n".join(system_parts))] + messages

    response = model_with_tools.invoke(messages)
    return {
        'message': [response],
    }


def route_tools(state: ChatState):
    return tools_condition(state, messages_key='message')


# --- Graph Construction ---

graph = StateGraph(ChatState)
tool_node = ToolNode(tools, messages_key='message')

graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', route_tools)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpointer)


# --- Auth Helpers ---

def _hash_password(password: str, salt: bytes | None = None) -> str:
    if salt is None:
        salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100_000)
    return f"{salt.hex()}:{digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, hash_hex = stored_hash.split(':')
        salt = bytes.fromhex(salt_hex)
        expected_hash = _hash_password(password, salt).split(':')[1]
        return hmac.compare_digest(hash_hex, expected_hash)
    except ValueError:
        return False


def register_user(username: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    if not username or not password:
        return False, "Username and password are required."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."

    password_hash = _hash_password(password)
    try:
        with db_lock:
            conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash),
            )
            conn.commit()
        return True, "Account created successfully! You can now log in."
    except sqlite3.IntegrityError:
        return False, "Username already exists."


def login_user(username: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    if not username or not password:
        return False, "Username and password are required."

    with db_lock:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if row and _verify_password(password, row[0]):
        return True, "Login successful!"
    return False, "Invalid username or password."


# --- Chat & Thread Helpers ---

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config.get('configurable', {}).get('thread_id')
        if thread_id:
            all_threads.add(thread_id)
    return list(all_threads)


def retrieve_user_threads(username: str) -> list[str]:
    with db_lock:
        rows = conn.execute(
            "SELECT thread_id FROM chat_titles WHERE username = ? ORDER BY rowid ASC",
            (username,),
        ).fetchall()
    return [row[0] for row in rows]


def save_thread_title(thread_id: str, title: str, username: str | None = None):
    with db_lock:
        conn.execute(
            """
            INSERT INTO chat_titles (thread_id, title, username)
            VALUES (?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                title = excluded.title,
                username = COALESCE(excluded.username, chat_titles.username)
            """,
            (thread_id, title, username),
        )
        conn.commit()


def retrieve_all_thread_titles() -> dict[str, str]:
    with db_lock:
        cursor = conn.execute("SELECT thread_id, title FROM chat_titles")
        rows = cursor.fetchall()
    return {thread_id: title for thread_id, title in rows}


def retrieve_user_thread_titles(username: str) -> dict[str, str]:
    with db_lock:
        rows = conn.execute(
            "SELECT thread_id, title FROM chat_titles WHERE username = ?",
            (username,),
        ).fetchall()
    return {thread_id: title for thread_id, title in rows}


def delete_thread(thread_id: str):
    with db_lock:
        conn.execute("DELETE FROM chat_titles WHERE thread_id = ?", (thread_id,))
        conn.execute("DELETE FROM rag_chunks WHERE thread_id = ?", (thread_id,))
        for table_name in ("checkpoints", "writes"):
            try:
                conn.execute(f"DELETE FROM {table_name} WHERE thread_id = ?", (thread_id,))
            except sqlite3.OperationalError:
                pass
        conn.commit()


# --- QA Cache Helpers ---

def get_cached_answer(question: str, threshold: float = 0.82) -> str | None:
    clean_q = question.strip()
    if not clean_q:
        return None

    with db_lock:
        rows = conn.execute("SELECT question, answer FROM qa_cache").fetchall()

    if not rows:
        return None

    # 1. Case-insensitive exact match
    lower_q = clean_q.lower()
    for cached_q, cached_a in rows:
        if cached_q.strip().lower() == lower_q:
            return cached_a

    # 2. TF-IDF cosine similarity match
    try:
        questions = [row[0] for row in rows]
        vectorizer = TfidfVectorizer().fit_transform([clean_q] + questions)
        similarities = cosine_similarity(vectorizer[0:1], vectorizer[1:]).flatten()
        best_idx = int(similarities.argmax())
        if similarities[best_idx] >= threshold:
            return rows[best_idx][1]
    except ValueError:
        return None

    return None


def save_qa_cache(question: str, answer: str):
    clean_q = question.strip()
    if not clean_q or not answer:
        return

    with db_lock:
        conn.execute(
            "INSERT INTO qa_cache (question, answer) VALUES (?, ?)",
            (clean_q, answer),
        )
        conn.commit()
