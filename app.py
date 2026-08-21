import streamlit as st
import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ------------------------------------------------------------
# 1. Load API key from .env or secrets
# ------------------------------------------------------------
load_dotenv()

# Try environment variable first, then Streamlit secrets
api_key = os.getenv("GROQ_API_KEY")
if not api_key and hasattr(st, "secrets"):
    api_key = st.secrets.get("GROQ_API_KEY")

if not api_key:
    st.error("❌ GROQ_API_KEY not found. Please set it in .env or Streamlit secrets.")
    st.stop()

# ------------------------------------------------------------
# 2. Streamlit page config
# ------------------------------------------------------------
st.set_page_config(
    page_title="Groq Chatbot",
    page_icon="⚡",
    layout="centered",
)

st.title("⚡ Groq Chatbot")
st.caption("Powered by Groq's fast inference – choose your model and start chatting.")

# ------------------------------------------------------------
# 3. Sidebar – model selection and settings
# ------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    # Available Groq models
    model_options = [
        "llama3-70b-8192",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
        "openai / gpt - oss - 120b",
    ]
    selected_model = st.selectbox("Select Model", model_options, index=0)

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.5,
        value=0.7,
        step=0.1,
        help="Higher = more creative, lower = more deterministic."
    )

    system_prompt = st.text_area(
        "System Prompt",
        value="You are a helpful assistant.",
        help="Instructions that guide the assistant's behaviour."
    )

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------
# 4. Initialise chat history
# ------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------------------------------------------------
# 5. Helper to get LLM instance
# ------------------------------------------------------------
def get_llm(model, temp):
    return ChatGroq(
        groq_api_key=api_key,
        model="openai/gpt-oss-120b",
        temperature=0.0,
    )

# ------------------------------------------------------------
# 6. Chat input
# ------------------------------------------------------------
if user_prompt := st.chat_input("Ask anything..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Build LangChain message list (System + history)
    messages = [SystemMessage(content=system_prompt)]
    for m in st.session_state.messages:
        if m["role"] == "user":
            messages.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            messages.append(AIMessage(content=m["content"]))

    # Get response
    try:
        llm = get_llm(selected_model, temperature)
        with st.spinner(f"Thinking with {selected_model}..."):
            response = llm.invoke(messages)
            assistant_reply = response.content
    except Exception as e:
        assistant_reply = f"❌ Error: {str(e)}"

    # Append assistant response
    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
    with st.chat_message("assistant"):
        st.markdown(assistant_reply)