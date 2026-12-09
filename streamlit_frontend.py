import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_backend import (
    chatbot,
    clear_thread_documents,
    delete_thread,
    get_cached_answer,
    get_thread_documents,
    login_user,
    model,
    register_user,
    retrieve_user_thread_titles,
    retrieve_user_threads,
    save_document_chunks,
    save_qa_cache,
    save_thread_title,
)


# --- Page Config (must be first Streamlit command) ---

st.set_page_config(
    page_title="LangGraph Chatbot",
    layout="wide",
)


# --- Auth Session State ---

if 'logged_in_user' not in st.session_state:
    st.session_state['logged_in_user'] = None


def logout_user():
    for key in ['logged_in_user', 'message_history', 'thread_id', 'chat_threads', 'thread_title']:
        st.session_state.pop(key, None)
    st.rerun()


def render_auth_page():
    _, center_col, _ = st.columns([1, 1.5, 1])
    with center_col:
        st.title("LangGraph Chatbot")
        login_tab, register_tab = st.tabs(["Login", "Register"])

        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)

                if submitted:
                    ok, msg = login_user(username, password)
                    if ok:
                        st.session_state['logged_in_user'] = username.strip()
                        st.rerun()
                    else:
                        st.error(msg)

        with register_tab:
            with st.form("register_form"):
                new_username = st.text_input("Username")
                new_password = st.text_input("Password", type="password")
                confirm_password = st.text_input("Confirm Password", type="password")
                submitted = st.form_submit_button("Register", use_container_width=True)

                if submitted:
                    if new_password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = register_user(new_username, new_password)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)


if st.session_state['logged_in_user'] is None:
    render_auth_page()
    st.stop()


# --- Helper Functions ---

current_user = st.session_state['logged_in_user']

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []


def load_conversation(thread_id):
    config = {'configurable': {'thread_id': thread_id}}
    state = chatbot.get_state(config=config)
    messages = state.values.get('message', [])

    formatted = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            formatted.append({'role': 'user', 'content': msg.content})
        elif isinstance(msg, AIMessage) and msg.content:
            formatted.append({'role': 'assistant', 'content': msg.content})
    return formatted


def give_title_to_chat(thread_id, first_message):
    prompt = (
        "Summarize this user message into a short 3-4 word chat title. "
        f"Return ONLY the title:\n\n{first_message}"
    )
    try:
        # Directly invoke the LLM model (no checkpointer needed)
        res = model.invoke([HumanMessage(content=prompt)])
        title = res.content.strip()
    except Exception as e:
        print(f"[DEBUG] Title generation failed for {thread_id}: {e}")
        title = first_message[:25] + ("..." if len(first_message) > 25 else "")

    st.session_state['thread_title'][thread_id] = title
    save_thread_title(thread_id, title, current_user)


def ai_only_stream(user_input, config, status_box, used_tools):
    stream = chatbot.stream(
        {'message': [HumanMessage(content=user_input)]},
        config=config,
        stream_mode='messages',
    )
    for chunk, metadata in stream:
        if isinstance(chunk, ToolMessage):
            tool_name = getattr(chunk, 'name', None) or 'tool'
            if tool_name not in used_tools:
                used_tools.append(tool_name)
            status_box.update(label=f"Using tool: {tool_name}...", state="running")
            status_box.write(f"**{tool_name}:** {chunk.content}")
        elif isinstance(chunk, AIMessage):
            tool_calls = getattr(chunk, 'tool_calls', None) or getattr(chunk, 'tool_call_chunks', None)
            if tool_calls:
                for tc in tool_calls:
                    name = tc.get('name') if isinstance(tc, dict) else getattr(tc, 'name', None)
                    if name and name not in used_tools:
                        used_tools.append(name)
                        status_box.update(label=f"Using tool: {name}...", state="running")
            if chunk.content:
                yield chunk.content

def delete_chat(thread_id):
    delete_thread(thread_id)
    if thread_id in st.session_state['chat_threads']:
        st.session_state['chat_threads'].remove(thread_id)
    st.session_state['thread_title'].pop(thread_id, None)

    if st.session_state['thread_id'] == thread_id:
        if st.session_state['chat_threads']:
            next_thread = st.session_state['chat_threads'][-1]
            st.session_state['thread_id'] = next_thread
            st.session_state['message_history'] = load_conversation(next_thread)
        else:
            reset_chat()

# --- Session State Setup ---

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_user_threads(current_user)

if 'thread_title' not in st.session_state:
    st.session_state['thread_title'] = retrieve_user_thread_titles(current_user)

add_thread(st.session_state['thread_id'])


# --- Sidebar ---

st.sidebar.title('LangGraph Chatbot')
st.sidebar.caption(f"Logged in as: **{current_user}**")

col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button('New Chat', use_container_width=True):
        reset_chat()
with col2:
    if st.button('Logout', use_container_width=True):
        logout_user()

st.sidebar.header('Knowledge Base (RAG)')

uploaded_file = st.sidebar.file_uploader(
    "Upload Files",
    type=["pdf", "txt", "md"],
)

if uploaded_file is not None:
    if st.sidebar.button("Add Document", use_container_width=True):
        count = save_document_chunks(
            st.session_state['thread_id'],
            uploaded_file.name,
            uploaded_file.getvalue(),
        )
        if count > 0:
            st.sidebar.success(f"Added {count} chunks from {uploaded_file.name}")
        else:
            st.sidebar.warning("Could not extract text from file.")

attached_docs = get_thread_documents(st.session_state['thread_id'])
if attached_docs:
    st.sidebar.caption("Attached: " + ", ".join(attached_docs))
    if st.sidebar.button("Clear Docs", use_container_width=True):
        clear_thread_documents(st.session_state['thread_id'])
        st.rerun()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    title = st.session_state['thread_title'].get(thread_id, "Untitled Chat")
    col1, col2 = st.sidebar.columns([4, 1])

    with col1:
        if st.button(title, key=f"select_{thread_id}", use_container_width=True):
            st.session_state['thread_id'] = thread_id
            st.session_state['message_history'] = load_conversation(thread_id)

    with col2:
        if st.button("🗑️", key=f"delete_{thread_id}"):
            delete_chat(thread_id)
            st.rerun()

# --- Chat Display ---

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])


# --- Chat Input ---

user_input = st.chat_input("Enter your input:")

if user_input:
    current_thread = st.session_state['thread_id']
    is_first_message = current_thread not in st.session_state['thread_title']

    if is_first_message:
        give_title_to_chat(current_thread, user_input)

    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input,
    })
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {'configurable': {'thread_id': current_thread}}
    has_docs = bool(attached_docs)
    cached_answer = None if has_docs else get_cached_answer(user_input)

    with st.chat_message("assistant"):
        if cached_answer is not None:
            st.status("No tool used (answered from cache)", state="complete", expanded=False)
            st.markdown(cached_answer)
            st.caption("Answered from cache")
            ai_message = cached_answer

            # Sync cached turn into LangGraph thread state without calling the LLM
            chatbot.update_state(
                config,
                {'message': [HumanMessage(content=user_input), AIMessage(content=cached_answer)]},
            )
        else:
            status_box = st.status("Thinking...", expanded=False)
            used_tools = []
            ai_message = st.write_stream(
                ai_only_stream(user_input, config, status_box, used_tools)
            )

            if used_tools:
                status_box.update(
                    label=f"Tool used: {', '.join(used_tools)}",
                    state="complete",
                    expanded=False,
                )
            else:
                status_box.update(
                    label="No tool used",
                    state="complete",
                    expanded=False,
                )
                # Only cache direct answers without attached docs or tool calls
                if not has_docs:
                    save_qa_cache(user_input, ai_message)

    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message,
    })

    if is_first_message:
        st.rerun()
