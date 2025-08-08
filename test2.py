# app.py
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os

# --- Config & environment tweaks ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # hide TF logs (if TF present)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

st.set_page_config(
    page_title="Orisun: Yoruba ↔ English Translator",
    page_icon="🌍",
    layout="centered"
)

# --- Header / style ---
st.markdown(
    """
    <style>
    .title { text-align:center; font-size:1.8rem; font-weight:700; color:#0b5394; }
    .subtitle { text-align:center; color:#6c6c6c; margin-bottom:18px; }
    .card { background:#ffffff; padding:18px; border-radius:12px; box-shadow: 0 4px 18px rgba(0,0,0,0.06); }
    </style>
    <div class="main-title">🌍 Linguo: Yoruba & English AI Translator</div>
    <div class="sub-text">Fast, accurate, and easy-to-use neural machine translation</div>
    """,
    unsafe_allow_html=True
)

# --- Model loading (cached) ---
@st.cache_resource
def load_model(repo_id: str = "HelpMumHQ/AI-translator-eng-to-9ja"):
    """
    Load tokenizer and seq2seq model from a Hugging Face repo.
    Returns (model, tokenizer, device).
    """
    # Use Auto* classes so the code adapts to the model architecture in the repo.
    tokenizer = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo_id)
    # Prefer GPU if available, else CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device

with st.spinner("Loading model — this may take a moment on first run..."):
    try:
        model, tokenizer, device = load_model()
    except Exception as e:
        st.error("Failed to load the model from Hugging Face. Check your internet connection and the repo id.")
        st.exception(e)
        st.stop()

# --- Languages & mapping ---
# The linked repo is an English-to-Nigeria-style translator model; we'll support Yoruba<->English.
# NOTE: the tokenizer may or may not expose named language tokens like 'yor_XX' — handle both cases.
LANGUAGES = {
    "Yoruba → English": {"src_tag": "yo", "tgt_tag": "en"},
    "English → Yoruba": {"src_tag": "en", "tgt_tag": "yo"},
}

direction = st.selectbox("Select translation direction", list(LANGUAGES.keys()))
src_tag = LANGUAGES[direction]["src_tag"]
tgt_tag = LANGUAGES[direction]["tgt_tag"]

input_text = st.text_area(
    f"Enter text in {direction.split(' → ')[0]}",
    height=160,
    placeholder="Type or paste text here..."
)

st.markdown("---")

col1, col2 = st.columns([1, 1])
with col1:
    translate_button = st.button("🚀 Translate", use_container_width=True)
with col2:
    clear_button = st.button("Clear")

if clear_button:
    st.experimental_rerun()

# --- Helper: determine target token id robustly ---
def get_forced_bos_token_id(tokenizer, tgt_tag):
    """
    Try several strategies to obtain a token id that forces the decoder to generate the
    target language. Returns an int token id or None.
    """
    # 1) Look for language code mapping used by MBART-like tokenizers
    try:
        # some tokenizers have a dict 'lang_code_to_id' mapping strings like 'yor_XX' or 'en_XX' to ids
        if hasattr(tokenizer, "lang_code_to_id"):
            # try both forms (with/without suffix)
            for candidate in (f"{tgt_tag}_XX", tgt_tag):
                if candidate in tokenizer.lang_code_to_id:
                    return tokenizer.lang_code_to_id[candidate]
    except Exception:
        pass

    # 2) Look for explicit special token like '<en>' or '<yor>'
    for cand in (f"<{tgt_tag}>", f"<{tgt_tag}_XX>", f"</s>"):
        try:
            tok_id = tokenizer.convert_tokens_to_ids(cand)
            if tok_id and tok_id != tokenizer.unk_token_id:
                return tok_id
        except Exception:
            pass

    # 3) Fall back to model config decoder_start_token_id (common for some seq2seq models)
    try:
        dsid = getattr(model.config, "decoder_start_token_id", None)
        if dsid is not None:
            return int(dsid)
    except Exception:
        pass

    # Not found — return None (we'll call generate without forcing a language token)
    return None

# --- Do translation ---
if translate_button:
    if not input_text.strip():
        st.warning("Please enter some text to translate.")
    else:
        with st.spinner("Translating..."):
            # Tokenize input
            encoded = tokenizer(
                input_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)

            # Try to get a forced language token id; if we get one, pass forced_bos_token_id
            forced_bos = get_forced_bos_token_id(tokenizer, tgt_tag)
            gen_kwargs = {
                "max_length": 512,
                "num_beams": 5,
                "early_stopping": True,
            }
            if forced_bos is not None:
                gen_kwargs["forced_bos_token_id"] = forced_bos

            try:
                out = model.generate(**encoded, **gen_kwargs)
                translation = tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
            except Exception as e:
                # If generation fails, show helpful info and try a simpler call
                st.warning("Generation raised an error when using language forcing — retrying without forcing.")
                try:
                    out = model.generate(**encoded, max_length=512, num_beams=5)
                    translation = tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
                except Exception as e2:
                    st.error("Translation failed.")
                    st.exception(e2)
                    translation = None

        if translation:
            st.markdown("### ✅ Translation")
            st.success(translation)
            # optional: show the raw generation tokens for debugging
            with st.expander("Show debug info (tokens)"):
                st.write({
                    "forced_bos_token_id_used": forced_bos,
                    "input_length": len(input_text),
                })

# --- Footer / tips ---
st.markdown(
    """
    ---
    Model loaded from: **HelpMumHQ/AI-translator-eng-to-9ja** on Hugging Face.
    If you see issues (wrong language produced), try switching direction or re-saving the model with explicit language tokens.
    """
)