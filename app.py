import json
import requests
import streamlit as st

OLLAMA_BASE_URL = "http://localhost:11434"
TAGS_ENDPOINT = f"{OLLAMA_BASE_URL}/api/tags"
CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
def get_ollama_models() -> list[str]:
    """Ollama se installed models ki list nikalta hai."""
    try:
        r = requests.get(TAGS_ENDPOINT, timeout=10)
        r.raise_for_status()
        data = r.json()
        models = [m["name"] for m in data.get("models", []) if "name" in m]
        return models
    except Exception:
        return []


def reset_chat():
    st.session_state.messages = []


def ollama_chat(model: str, messages: list[dict], stream: bool = True) -> str:
    payload = {"model": model, "messages": messages, "stream": stream}

    try:
        if not stream:
            r = requests.post(CHAT_ENDPOINT, json=payload, timeout=120)
            r.raise_for_status()
            data = r.json()
            return data["message"]["content"]

        r = requests.post(CHAT_ENDPOINT, json=payload, stream=True, timeout=120)
        r.raise_for_status()

        full_text = ""
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            chunk = json.loads(line)
            if "message" in chunk and "content" in chunk["message"]:
                full_text += chunk["message"]["content"]
            if chunk.get("done", False):
                break
        return full_text

    except requests.exceptions.ConnectionError:
        return "Error: Ollama server connect nahi ho raha (localhost:11434). Ollama install/running check karo."
    except requests.exceptions.Timeout:
        return "Error: Request timeout. Model heavy ho sakta hai; dubara try karo."
    except requests.exceptions.HTTPError as e:
        return f"Error: HTTP issue: {e}\n{getattr(e.response, 'text', '')}"
    except Exception as e:
        return f"Error: {e}"


st.set_page_config(page_title="Local LLM Chat (Ollama + Streamlit)", layout="wide")

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar controls
with st.sidebar:
    st.title("Controls")

    models = get_ollama_models()
    if models:
        model = st.selectbox("Model", options=models)
    else:
        st.warning("Models load nahi ho rahe. Manual model name type karo (e.g., llama3.2).")
        model = st.text_input("Model name", value="llama3.2")

    st.button("Reset / Clear Chat", on_click=reset_chat)

    st.divider()
    st.subheader("Conversation History")

    if not st.session_state.messages:
        st.caption("Abhi koi messages nahi.")
    else:
        for i, m in enumerate(st.session_state.messages, start=1):
            role = m.get("role", "unknown")
            content = (m.get("content", "") or "").strip().replace("\n", " ")
            if len(content) > 70:
                content = content[:70] + "..."
            st.write(f"{i}. {role}: {content}")

# Main UI
st.title("Streamlit Chat with Local Ollama LLM")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_text = st.chat_input("Apna question yahan likho...")

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        reply = ollama_chat(model=model, messages=st.session_state.messages, stream=True)
        placeholder.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
