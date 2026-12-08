# LangGraph Chatbot

A multi-user conversational AI chatbot built with **LangGraph**, **LangChain Groq**, **SQLite**, and **Streamlit**.

## Features
- **User Authentication:** Simple login and registration backed by SQLite with PBKDF2-HMAC-SHA256 password hashing.
- **Persistent Conversations:** Chat history and thread titles are stored in `chatbot_state.db` and scoped per user.
- **Auto-Generated Chat Titles:** Automatically summarizes the first message into a short title.
- **Streaming Responses:** Real-time token streaming in the Streamlit chat UI.
- **Thread Management:** Create new chats, switch between past conversations, or delete threads.

## Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd langgraph-chatbot
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. **Run the app**
   ```bash
   streamlit run streamlit_frontend.py
   ```
