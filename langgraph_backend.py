import hashlib
import hmac
import os
import sqlite3
import threading
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# --- Environment & Model Setup ---

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.environ.get("GROQ_API_KEY"),
    max_tokens=1024,
)


# --- State Definition ---

class ChatState(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]


# --- Graph Nodes ---

def chat_node(state: ChatState):
    messages = state['message']
    response = model.invoke(messages)
    return {
        'message': [response],
    }


# --- Database & Checkpointer Setup ---

conn = sqlite3.connect(
    database='chatbot_state.db',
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
    # Migrate existing chat_titles table if username column is missing
    columns = [row[1] for row in conn.execute("PRAGMA table_info(chat_titles)").fetchall()]
    if 'username' not in columns:
        conn.execute("ALTER TABLE chat_titles ADD COLUMN username TEXT")
    conn.commit()


# --- Graph Construction ---

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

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


def delete_thread(thread_id:str):
    conn.execute("DELETE FROM chat_titles WHERE thread_id = ?", (thread_id,))
    for table_name in ("checkpoints", "writes"):
        try:
            conn.execute(f"DELETE FROM {table_name} WHERE thread_id = ?", (thread_id,))
        except sqlite3.OperationalError:
            pass

    conn.commit()