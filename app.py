"""Run locally: python -m streamlit run app.py"""

import os
from pathlib import Path

import streamlit as st
import torch
from huggingface_hub import hf_hub_download

from inference import DemoEngine, conversation_prompt

# Your private Hugging Face model repository.
# Store a read token in Streamlit's Secrets as HF_TOKEN, not in this source file.
MODEL_REPO_ID = "lmaox-d/scigptdemo"
# For each release, paste its full Hugging Face commit hash here and update GitHub.
# That pins the released model and changes Streamlit's model cache key.
MODEL_REVISION = "main"
MODEL_FILENAME = "demo_model.pth"

st.set_page_config(page_title="ScienceGPT", page_icon="🧪")
st.title("ScienceGPT")
st.caption("A small language model trained from scratch. Experimental outputs may be inaccurate.")


def get_hf_token():
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        return st.secrets.get("HF_TOKEN")
    except FileNotFoundError:
        # A local preview using the bundled checkpoint needs no token/secrets file.
        return None


@st.cache_resource(show_spinner="Loading ScienceGPT…")
def load_engine(repo_id, revision, local_stamp):
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    if repo_id:
        path = hf_hub_download(repo_id=repo_id, filename=MODEL_FILENAME,
                               revision=revision, token=get_hf_token() or False)
    else:
        path = Path(__file__).with_name(MODEL_FILENAME)
    return DemoEngine(path)


local_file = Path(__file__).with_name(MODEL_FILENAME)
if not MODEL_REPO_ID and not local_file.exists():
    st.info("Add demo_model.pth beside app.py for a local test, or set MODEL_REPO_ID and add HF_TOKEN to Streamlit's Secrets for a private model repository.")
    st.stop()

try:
    engine = load_engine(MODEL_REPO_ID, MODEL_REVISION,
                         local_file.stat().st_mtime_ns if local_file.exists() and not MODEL_REPO_ID else 0)
except Exception as exc:
    st.error("The model could not be loaded. Check the repository, revision, HF_TOKEN in app settings, and checkpoint compatibility.")
    # Avoid showing download exceptions that may contain authentication details.
    st.code(type(exc).__name__)
    st.stop()

with st.sidebar:
    mode = st.selectbox("Mode", ["Text completion", "Conversation (experimental)"])
    if mode == "Text completion":
        st.caption("Best for this base model. Try: Photosynthesis is the process by which")
    else:
        st.caption("Includes recent messages in the prompt. Conversation training is still needed for reliable replies.")
    limit = min(192, engine.cfg.block_size - 2)
    max_tokens = st.slider("Maximum new tokens", 1, limit, min(96, limit))
    temperature = st.slider("Temperature", 0.1, 1.5, 0.8, 0.1)
    st.caption(f"Checkpoint step: {engine.step} · CPU demo")
    if st.button("Clear conversation"):
        st.session_state.messages = []

if st.session_state.get("mode") != mode:
    st.session_state.messages = []
    st.session_state.mode = mode
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Send a message or a sentence starter…", max_chars=2000):
    if not prompt.strip():
        st.stop()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    full_prompt = conversation_prompt(st.session_state.messages) if mode.startswith("Conversation") else prompt
    with st.chat_message("assistant"):
        try:
            ids, truncated = engine.prepare_prompt(full_prompt, max_tokens)
            if truncated:
                st.caption("Using the most recent part of the prompt to fit the model's context window.")
            response = st.write_stream(engine.stream(ids, max_tokens, temperature))
            if not response:
                response = "[The model ended its response immediately. Try another prompt.]"
                st.write(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            # Display history is private to this session; no conversation logging.
            st.session_state.messages = st.session_state.messages[-24:]
        except Exception:
            st.error("Generation failed. Try a shorter prompt or fewer new tokens.")
