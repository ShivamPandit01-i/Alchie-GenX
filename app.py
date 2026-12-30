import os
import hashlib
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader


# ============================================================
# 1. CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_NAME = "Alchie GenX"
GROQ_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4

st.set_page_config(
    page_title=f"{APP_NAME} | AI Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. BUILT-IN KNOWLEDGE
# ============================================================
DOCUMENTS = [
    {
        "title": "Introduction to Artificial Intelligence",
        "category": "AI",
        "content": (
            "Artificial Intelligence is a branch of computer science that "
            "enables machines to perform tasks requiring human intelligence. "
            "Applications include robotics, expert systems, speech recognition, "
            "computer vision and natural language processing."
        ),
    },
    {
        "title": "Machine Learning Fundamentals",
        "category": "ML",
        "content": (
            "Machine Learning is a subset of artificial intelligence. It allows "
            "systems to learn patterns from data. Its main types are supervised "
            "learning, unsupervised learning and reinforcement learning."
        ),
    },
    {
        "title": "Python Programming",
        "category": "Python",
        "content": (
            "Python is a high-level interpreted programming language known for "
            "its readable syntax. It is widely used in automation, web development, "
            "data science and artificial intelligence."
        ),
    },
    {
        "title": "Java Programming",
        "category": "Java",
        "content": (
            "Java is an object-oriented, class-based programming language. It uses "
            "the Java Virtual Machine and supports inheritance, polymorphism, "
            "encapsulation and abstraction."
        ),
    },
    {
        "title": "Natural Language Processing",
        "category": "NLP",
        "content": (
            "Natural Language Processing helps computers understand, interpret "
            "and generate human language. Applications include chatbots, machine "
            "translation, sentiment analysis and summarization."
        ),
    },
    {
        "title": "Neural Networks and Deep Learning",
        "category": "Deep Learning",
        "content": (
            "Neural networks are computational models inspired by the human brain. "
            "They contain interconnected neurons arranged in input, hidden and "
            "output layers. Deep learning uses multiple hidden layers."
        ),
    },
    {
        "title": "Retrieval Augmented Generation",
        "category": "RAG",
        "content": (
            "Retrieval Augmented Generation combines information retrieval with "
            "generative AI. Relevant documents are retrieved from a knowledge "
            "base and supplied to a language model as context."
        ),
    },
]


# ============================================================
# 3. MODES AND SUGGESTIONS
# ============================================================
MODES = {
    "General Chat": "Everyday conversations, questions and ideas.",
    "Study Mode": "Understand concepts and ask questions about documents.",
    "Coding Assistant": "Programming, DSA, debugging and algorithms.",
    "Writing Assistant": "Emails, assignments, notes and writing.",
}

SUGGESTIONS = {
    "General Chat": [
        "Introduce yourself, Alchie.",
        "Tell me an interesting fact.",
        "Help me plan my day.",
    ],
    "Study Mode": [
        "Explain Artificial Intelligence.",
        "Explain Machine Learning with examples.",
        "How can you help me study a PDF?",
    ],
    "Coding Assistant": [
        "Explain Java OOP concepts.",
        "Teach me a DSA problem.",
        "Help me debug Python code.",
    ],
    "Writing Assistant": [
        "Write a professional email.",
        "Create concise revision notes.",
        "Improve my paragraph.",
    ],
}


# ============================================================
# 4. SESSION STATE
# ============================================================
DEFAULTS = {
    "messages": [],
    "pdf_documents": [],
    "pdf_embeddings": None,
    "pdf_upload_fingerprint": None,
    "pending_pdf_clear": False,
    "active_mode": "General Chat",
    "pending_prompt": None,
    "saved_chats": [],
    "message_feedback": {},
}

for key, default in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default.copy() if isinstance(default, list) else default


# ============================================================
# 5. STYLING
# ============================================================
st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #111114; color: #F2F0F7; }
    header[data-testid="stHeader"] { background: rgba(17,17,20,.92); }
    .block-container { max-width: 1240px; padding-top: 1.4rem; padding-bottom: 3rem; }
    section[data-testid="stSidebar"] { background: #17171B; border-right: 1px solid #2B2B32; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
    .brand { font-size: 25px; font-weight: 800; letter-spacing: -1px; color: #F5F3FA; }
    .brand-accent { color: #A78BFA; }
    .brand-sub { font-size: 9px; letter-spacing: 2px; color: #777783; margin-top: 5px; }
    .topbar { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid #2B2B32; padding-bottom:15px; margin-bottom:23px; }
    .topbar-title { color:#EAE7F1; font-size:14px; font-weight:650; }
    .online-status { color:#8DD9AE; font-size:11px; padding:6px 12px; border:1px solid rgba(100,200,140,.22); background:rgba(100,200,140,.07); border-radius:30px; }
    .hero { background:#1A1A20; border:1px solid #303039; border-radius:18px; padding:32px; min-height:265px; display:flex; flex-direction:column; justify-content:center; }
    .hero-label { color:#B49AFF; font-size:10px; font-weight:750; letter-spacing:2.2px; margin-bottom:14px; }
    .hero-title { color:#F7F5FB; font-size:clamp(30px,4vw,43px); font-weight:800; letter-spacing:-1.5px; line-height:1.15; margin:0 0 15px; }
    .hero-title span { color:#B69BFF; }
    .hero-description { color:#A1A1AC; font-size:13px; line-height:1.8; max-width:450px; margin:0; }
    .hero-footer { color:#888894; font-size:11px; margin-top:20px; }
    .stat-card { background:#1A1A20; border:1px solid #303039; border-radius:13px; padding:15px; min-height:88px; }
    .stat-label { font-size:9px; color:#858590; letter-spacing:1.2px; }
    .stat-value { color:#EAE7F1; font-size:20px; font-weight:750; margin-top:7px; }
    .stat-note { color:#777783; font-size:10px; margin-top:2px; }
    .section-title { color:#ECEAF2; font-size:17px; font-weight:700; margin-bottom:3px; }
    .section-subtitle { color:#858590; font-size:11px; margin-bottom:14px; }
    .stButton button { background:#202027; color:#E8E5EF; border:1px solid #35353F; border-radius:10px; min-height:41px; font-size:12px; transition:all .2s ease; }
    .stButton button:hover { background:#292531; border-color:#9979E8; color:white; }
    .stButton button[kind="primary"] { background:#8968DC; border-color:#8968DC; color:white; font-weight:700; }
    .stButton button[kind="primary"]:hover { background:#9B7BE9; border-color:#9B7BE9; }
    div[data-testid="stChatMessage"] { background:#1A1A20; border:1px solid #303039; border-radius:14px; padding:13px 15px; margin-bottom:11px; }
    [data-testid="stChatInput"] { background:#1A1A20; border:1px solid #3A3944; border-radius:14px; }
    [data-testid="stChatInput"]:focus-within { border-color:#9979E8; }
    .footer { color:#686873; text-align:center; font-size:10px; padding:26px 0 5px; }
    /* Readable chat typography */
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        font-size: 15.5px;
        line-height: 1.75;
        color: #E9E6F0;
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
        font-size: 15px;
        line-height: 1.7;
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {
        color: #F5F2FB;
        line-height: 1.35;
    }
    div[data-testid="stChatMessage"] pre {
        border: 1px solid #383542;
        border-radius: 10px;
    }
    div[data-testid="stChatMessage"] code {
        font-size: 13.5px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        scrollbar-width: thin;
        scrollbar-color: #66558D #1A1A20;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        scrollbar-width: thin;
        scrollbar-color: #66558D #1A1A20;
    }
    .chat-panel-hint {
        color: #858590;
        font-size: 11px;
        margin: 0 0 8px 2px;
    }
    .chat-empty-state {
        text-align: center;
        padding: 55px 18px;
        color: #A6A2B0;
    }
    .chat-empty-state .spark {
        color: #B69BFF;
        font-size: 30px;
        margin-bottom: 10px;
    }
    .chat-empty-state .title {
        color: #F1EDF8;
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 7px;
    }
    .chat-empty-state .sub {
        color: #92909D;
        font-size: 13px;
        line-height: 1.6;
    }
    .stButton button[kind="secondary"] {
        min-height: 28px;
        padding: 2px 9px;
        font-size: 11px;
        border-radius: 8px;
        background: transparent;
        border-color: #34313E;
    }
    @media(max-width:760px) {
        .block-container{padding-top:1rem;}
        .hero{padding:22px;min-height:220px;}
        .hero-title{font-size:31px;}
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {font-size:15px;}
    }

    /* Premium landing experience */
    .landing-shell {
        position: relative;
        overflow: hidden;
        background: radial-gradient(circle at 82% 18%, rgba(139,92,246,.17), transparent 31%),
                    linear-gradient(135deg, #1B1A22 0%, #17171D 55%, #211B2D 100%);
        border: 1px solid #393344;
        border-radius: 22px;
        padding: 34px 36px;
        min-height: 285px;
        box-shadow: 0 18px 55px rgba(0,0,0,.18);
    }
    .landing-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        color: #C4B5FD;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 18px;
    }
    .landing-title {
        color: #FAF8FF;
        font-size: clamp(34px, 4.3vw, 52px);
        line-height: 1.08;
        letter-spacing: -2px;
        font-weight: 820;
        margin: 0 0 15px;
    }
    .landing-title span { color: #B69BFF; }
    .landing-copy {
        color: #B2AEBB;
        font-size: 14px;
        line-height: 1.8;
        max-width: 570px;
        margin: 0;
    }
    .landing-pills { display:flex; flex-wrap:wrap; gap:8px; margin-top:22px; }
    .landing-pill {
        border:1px solid #40384E;
        background:rgba(167,139,250,.08);
        color:#CFC4E9;
        border-radius:30px;
        padding:7px 11px;
        font-size:10px;
        letter-spacing:.2px;
    }
    .landing-kicker {
        color:#B9B4C3;
        font-size:11px;
        font-weight:750;
        letter-spacing:1.5px;
        text-transform:uppercase;
        margin: 25px 0 12px;
    }
    .mode-card {
        background:linear-gradient(160deg,#1D1C24,#19181F);
        border:1px solid #34313D;
        border-radius:15px;
        padding:16px 15px 13px;
        min-height:125px;
        transition:border-color .2s ease, transform .2s ease;
    }
    .mode-icon { font-size:20px; margin-bottom:9px; }
    .mode-name { color:#F0EDF6; font-size:13px; font-weight:750; margin-bottom:5px; }
    .mode-desc { color:#96919F; font-size:10px; line-height:1.55; }
    .landing-note {
        color:#85808F;
        font-size:11px;
        line-height:1.6;
        margin-top:12px;
    }
    @media(max-width:760px) {
        .landing-shell { padding:25px 22px; min-height:unset; }
        .landing-title { font-size:35px; letter-spacing:-1.3px; }
        .landing-copy { font-size:13px; }
        .mode-card { min-height:115px; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 6. MODEL AND EMBEDDINGS
# ============================================================
@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Preparing built-in knowledge...")
def load_static_embeddings():
    model = load_embedding_model()
    texts = [item["content"] for item in DOCUMENTS]
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def encode_texts(texts: list[str]) -> np.ndarray:
    model = load_embedding_model()
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


# ============================================================
# 7. PDF EXTRACTION AND PROCESSING
# ============================================================
def extract_pdf_chunks(uploaded_files: list[Any]) -> list[dict]:
    chunks = []
    chunk_size = 180
    overlap = 30
    step = chunk_size - overlap

    for uploaded_file in uploaded_files:
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)

        if reader.is_encrypted:
            raise ValueError(f"'{uploaded_file.name}' is password protected.")

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            words = page_text.split()

            for start in range(0, len(words), step):
                chunk_text = " ".join(words[start:start + chunk_size]).strip()
                if chunk_text:
                    chunks.append({
                        "title": uploaded_file.name,
                        "category": "Uploaded PDF",
                        "content": chunk_text,
                        "page": page_number,
                    })

    return chunks


def process_pdfs(uploaded_files: list[Any]) -> int:
    # Build everything locally first so a failed upload never leaves stale
    # documents active in the current chat.
    chunks = extract_pdf_chunks(uploaded_files)
    if not chunks:
        st.session_state.pdf_documents = []
        st.session_state.pdf_embeddings = None
        return 0

    vectors = encode_texts([item["content"] for item in chunks])
    st.session_state.pdf_documents = chunks
    st.session_state.pdf_embeddings = vectors
    return len(chunks)


# ============================================================
# 8. SEMANTIC RETRIEVAL
# ============================================================
def retrieve_documents(
    question: str,
    top_k: int = TOP_K,
    pdf_only: bool = False,
    static_only: bool = False,
) -> list[dict]:
    pdf_documents = st.session_state.pdf_documents
    pdf_vectors = st.session_state.pdf_embeddings

    if pdf_only and pdf_documents and pdf_vectors is not None:
        documents = pdf_documents
        vectors = pdf_vectors
    else:
        static_vectors = load_static_embeddings()
        if static_only:
            documents = DOCUMENTS
            vectors = static_vectors
        else:
            documents = DOCUMENTS + pdf_documents
            if pdf_vectors is not None and len(pdf_vectors):
                vectors = np.vstack((static_vectors, pdf_vectors)).astype(np.float32, copy=False)
            else:
                vectors = static_vectors

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    query_vector = encode_texts([question])

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    count = min(top_k, len(documents))
    scores, indices = index.search(query_vector, count)

    results = []
    for score, position in zip(scores[0], indices[0]):
        if position < 0:
            continue
        source = documents[int(position)].copy()
        source["score"] = float(score)
        results.append(source)
    return results


# ============================================================
# 9. GROQ RESPONSE
# ============================================================
def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY nahi mili. Project folder ki .env file mein key check karo."
        )
    return Groq(api_key=api_key, timeout=60.0, max_retries=2)


def mode_instructions(mode: str) -> str:
    common = (
        f"You are {APP_NAME}, a helpful AI assistant. Be accurate, friendly, "
        "clear and respectful. Match the user's language. If the user writes in "
        "Hinglish, reply naturally in Hinglish. Do not claim to have performed "
        "actions or tests that you have not performed."
    )
    specific = {
        "General Chat": "Handle everyday questions, conversations, explanations and brainstorming. Do not force unrelated topics into academic answers.",
        "Study Mode": "Teach step by step. Use simple explanations, definitions, examples and exam-ready summaries when useful. For questions about uploaded documents, prioritize the supplied retrieved context and do not invent page references.",
        "Coding Assistant": "Help with programming, Java, Python, DSA, algorithms and debugging. Explain assumptions and edge cases. When asked for code, provide a complete usable file or complete replacement section rather than disconnected fragments.",
        "Writing Assistant": "Help draft, rewrite, polish and summarize content. Preserve the user's intended meaning and do not invent facts, names or commitments.",
    }
    return f"{common}\n\nCurrent mode: {mode}.\n{specific[mode]}"


def is_explicit_pdf_request(text: str) -> bool:
    value = text.lower()
    document_terms = (
        "pdf", "document", "uploaded file", "attached file", "this file",
        "the file", "in the file", "from the file", "according to",
        "as per the document", "in this document", "from this document",
        "page ", "uploaded document", "attached document",
    )
    return any(term in value for term in document_terms)


def generate_response(user_text: str, mode: str, history: list[dict]) -> tuple[str, list[dict]]:
    client = get_groq_client()
    uploaded_docs = st.session_state.pdf_documents
    normalized_prompt = user_text.lower().strip()
    summary_intent = any(
        term in normalized_prompt
        for term in ("summarize", "summarise", "summary", "सारांश", "short notes", "make notes")
    )
    refers_to_uploaded_pdf = is_explicit_pdf_request(normalized_prompt) or normalized_prompt in {
        "summarize it", "summarise it", "summarize this", "summarise this",
        "iska summary", "pdf ka summary", "summary", "summarize", "summarise",
        "short notes", "make notes",
    }
    wants_pdf_summary = bool(uploaded_docs) and summary_intent and refers_to_uploaded_pdf
    explicit_pdf_question = bool(uploaded_docs) and is_explicit_pdf_request(user_text)

    # An attached PDF must not hijack ordinary General Chat questions.
    use_document_context = mode == "Study Mode" or explicit_pdf_question
    pdf_only_retrieval = explicit_pdf_question and not wants_pdf_summary
    sources = (
        retrieve_documents(
            user_text,
            pdf_only=pdf_only_retrieval,
            static_only=(mode == "Study Mode" and not explicit_pdf_question),
        )
        if use_document_context and not wants_pdf_summary
        else []
    )

    messages = [{"role": "user", "content": mode_instructions(mode)}]

    for item in history[-10:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})

    current_prompt = user_text
    if wants_pdf_summary:
        document_names = list(dict.fromkeys(item["title"] for item in uploaded_docs))
        full_document_text = "\n\n".join(
            f"[File: {item['title']} | Page {item.get('page', 'N/A')}]\n{item['content']}"
            for item in uploaded_docs
        )
        max_chars = 50000
        was_truncated = len(full_document_text) > max_chars
        if was_truncated:
            # Keep both the opening and closing parts instead of silently losing
            # the document's final sections.
            half = max_chars // 2
            full_document_text = (
                full_document_text[:half]
                + "\n\n[Middle portion omitted because the document exceeds the safe context limit.]\n\n"
                + full_document_text[-half:]
            )
        truncation_note = (
            "The extracted document was longer than the safe context limit. "
            "Clearly disclose that only the beginning and ending portions were supplied. "
            if was_truncated else ""
        )
        current_prompt = (
            f"User request: {user_text}\n\n"
            f"Uploaded PDF file(s): {', '.join(document_names)}\n\n"
            "The following is extracted text from the uploaded PDF document(s). "
            "Summarize only the actual supplied content. Include an overview, section-wise "
            "explanation where possible, key concepts, important facts, and a concise "
            "conclusion. Do not invent missing sections, facts, or page references. "
            f"{truncation_note}\nDOCUMENT TEXT:\n{full_document_text}"
        )
    elif use_document_context:
        if sources:
            context_parts = []
            for source in sources:
                page = source.get("page")
                page_text = f"Page: {page}" if page else "Built-in knowledge source"
                context_parts.append(
                    f"Source: {source['title']}\n{page_text}\nContent: {source['content']}"
                )
            context = "\n\n---\n\n".join(context_parts)
        else:
            context = "No matching knowledge chunks were retrieved."

        current_prompt = (
            f"Question: {user_text}\n\nRetrieved context:\n{context}\n\n"
            "Answer the question. Use the retrieved context when relevant. "
            "If it does not contain the answer, say that the available documents "
            "do not provide enough information, then distinguish any general explanation. "
            "Do not invent PDF content or page references."
        )

    messages.append({"role": "user", "content": current_prompt})

    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        include_reasoning=False,
        reasoning_effort="medium",
        temperature=0.6,
        max_completion_tokens=2048,
    )

    answer = completion.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("Groq returned an empty response. Please try again.")
    return answer.strip(), sources


# ============================================================
# 10. DISPLAY HELPERS
# ============================================================
def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("📎 Retrieved sources"):
        for number, source in enumerate(sources, start=1):
            location = f" · Page {source['page']}" if source.get("page") else " · Built-in knowledge"
            st.markdown(
                f"**{number}. {source['title']}**{location}  \n"
                f"<small>Similarity: {source['score']:.3f}</small>",
                unsafe_allow_html=True,
            )
            st.write(source["content"])


def save_current_chat() -> None:
    if not st.session_state.messages:
        return
    snapshot = [dict(message) for message in st.session_state.messages]
    first_user_message = next(
        (m["content"] for m in snapshot if m.get("role") == "user"),
        "New conversation",
    )
    title = first_user_message[:42] + ("…" if len(first_user_message) > 42 else "")
    st.session_state.saved_chats.insert(0, {"title": title, "messages": snapshot})
    st.session_state.saved_chats = st.session_state.saved_chats[:10]


# ============================================================
# 11. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        '<div class="brand">✦ Alchie <span class="brand-accent">GenX</span></div>'
        '<div class="brand-sub">YOUR PERSONAL AI WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("#### AI Workspace")

    selected_mode = st.radio(
        "Choose a mode",
        list(MODES.keys()),
        index=list(MODES.keys()).index(st.session_state.active_mode),
        label_visibility="collapsed",
        format_func=lambda mode: {
            "General Chat": "💬  General Chat",
            "Study Mode": "📚  Study Mode",
            "Coding Assistant": "⌘  Coding Assistant",
            "Writing Assistant": "✎  Writing Assistant",
        }[mode],
    )
    st.session_state.active_mode = selected_mode
    st.caption(MODES[selected_mode])

    st.divider()
    st.markdown("#### Workspace")

    if st.button("＋ New Chat", type="primary", use_container_width=True):
        save_current_chat()
        st.session_state.messages = []
        st.session_state.message_feedback = {}
        st.session_state.pending_prompt = None
        st.rerun()

    if st.session_state.saved_chats:
        with st.expander("Previous conversations"):
            for index, chat in enumerate(st.session_state.saved_chats):
                if st.button(chat["title"], key=f"saved_chat_{index}", use_container_width=True):
                    st.session_state.messages = [dict(m) for m in chat["messages"]]
                    st.rerun()
            if st.button("Clear saved conversations", key="clear_saved_chats", use_container_width=True):
                st.session_state.saved_chats = []
                st.rerun()

    if st.button("Clear Current Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.message_feedback = {}
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()
    st.markdown("#### AI Stack")
    st.caption("Groq · Language model")
    st.caption("MiniLM · Semantic embeddings")
    st.caption("FAISS · Similarity search")
    st.caption(f"Knowledge chunks: {len(DOCUMENTS) + len(st.session_state.pdf_documents)}")
    st.caption("Alchie GenX · Developer build")


# ============================================================
# 12. MAIN HEADER
# ============================================================
active_mode = st.session_state.active_mode
st.markdown(
    f'<div class="topbar"><div class="topbar-title">{active_mode}</div>'
    '<div class="online-status">● Workspace ready</div></div>',
    unsafe_allow_html=True,
)


# ============================================================
# 13. WELCOME SCREEN
# ============================================================
if not st.session_state.messages:
    st.markdown(
        """
        <section class="landing-shell">
            <div class="landing-eyebrow">✦ &nbsp; Meet your AI companion</div>
            <h1 class="landing-title">Your AI.<br><span>Your Space.</span><br>Your Next Move.</h1>
            <p class="landing-copy">
                Hey, I'm <strong style="color:#F4F0FC">Alchie</strong> — your intelligent companion
                for learning new things, solving problems, writing better and turning ideas into action.
                Tell me what you're working on. We'll figure it out together.
            </p>
            <div class="landing-pills">
                <span class="landing-pill">✧ Ask anything</span>
                <span class="landing-pill">⌘ Build &amp; code</span>
                <span class="landing-pill">▤ Learn from PDFs</span>
                <span class="landing-pill">✎ Create with AI</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="landing-kicker">Choose what you want to do</div>', unsafe_allow_html=True)
    mode_columns = st.columns(4, gap="small")
    mode_details = [
        ("General Chat", "💬", "Talk through ideas, questions and everyday tasks."),
        ("Study Mode", "📚", "Understand concepts and learn from your PDFs."),
        ("Coding Assistant", "⌘", "Debug, practice DSA and build better code."),
        ("Writing Assistant", "✎", "Draft, rewrite and polish your content."),
    ]
    for column, (mode_name, mode_icon, mode_description) in zip(mode_columns, mode_details):
        with column:
            st.markdown(
                f'<div class="mode-card"><div class="mode-icon">{mode_icon}</div>'
                f'<div class="mode-name">{mode_name}</div>'
                f'<div class="mode-desc">{mode_description}</div></div>',
                unsafe_allow_html=True,
            )
            if st.button(
                "Open mode →",
                key=f"landing_mode_{mode_name}",
                use_container_width=True,
                type="primary" if active_mode == mode_name else "secondary",
            ):
                st.session_state.active_mode = mode_name
                st.rerun()

    st.markdown('<div class="landing-kicker">A good place to start</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Pick a prompt to start chatting, or type your own message in the box below.</div>',
        unsafe_allow_html=True,
    )
    prompt_columns = st.columns(3, gap="small")
    for index, suggestion in enumerate(SUGGESTIONS[active_mode]):
        with prompt_columns[index]:
            if st.button(
                f"✧  {suggestion}",
                key=f"welcome_prompt_{active_mode}_{index}",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = suggestion
                st.rerun()

    st.markdown(
        '<div class="landing-note">Your workspace is ready. Choose a mode, attach a PDF in the chat area below, or simply say hello to Alchie.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 14. SCROLLABLE CHAT HISTORY
# ============================================================
if st.session_state.messages:
    st.markdown(
        '<div class="chat-panel-hint">Conversation · Scroll inside this panel to revisit earlier messages</div>',
        unsafe_allow_html=True,
    )

    with st.container(height=620, border=True):
        for message_index, message in enumerate(st.session_state.messages):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    render_sources(message.get("sources", []))
                    feedback_key = str(message_index)
                    current_feedback = st.session_state.message_feedback.get(feedback_key)
                    feedback_cols = st.columns([0.08, 0.08, 0.84])
                    with feedback_cols[0]:
                        if st.button(
                            "👍",
                            key=f"feedback_up_{message_index}",
                            help="This response was helpful",
                            type="secondary",
                        ):
                            st.session_state.message_feedback[feedback_key] = "up"
                            st.rerun()
                    with feedback_cols[1]:
                        if st.button(
                            "👎",
                            key=f"feedback_down_{message_index}",
                            help="This response needs improvement",
                            type="secondary",
                        ):
                            st.session_state.message_feedback[feedback_key] = "down"
                            st.rerun()
                    if current_feedback == "up":
                        st.caption("Thanks for your feedback!")
                    elif current_feedback == "down":
                        st.caption("Thanks — I'll use that feedback to improve this conversation.")


# ============================================================
# 16. CHAT INPUT AND GENERATION
# ====================================================
# ============================================================
# 15. PDF ATTACHMENT + CHAT INPUT
# ============================================================
st.markdown("#### 📎 Add a PDF to this chat")
st.caption("Upload a text-based PDF to summarize it or ask questions. Alchie will still answer normal questions without using the PDF unless you refer to it.")

# Clear the uploader before creating its widget on the rerun triggered below.
if st.session_state.pending_pdf_clear:
    st.session_state["chat_pdf_uploader"] = None
    st.session_state.pdf_documents = []
    st.session_state.pdf_embeddings = None
    st.session_state.pdf_upload_fingerprint = None
    st.session_state.pending_pdf_clear = False

uploaded_files = st.file_uploader(
    "Attach PDF", type=["pdf"], accept_multiple_files=True,
    key="chat_pdf_uploader", label_visibility="collapsed",
    help="Text-based PDFs are supported. Scanned/image-only PDFs need OCR, which is not included yet.",
)

if uploaded_files:
    fingerprint_hash = hashlib.sha256()
    for uploaded_file in uploaded_files:
        fingerprint_hash.update(uploaded_file.name.encode("utf-8", errors="ignore"))
        fingerprint_hash.update(uploaded_file.getvalue())
    upload_fingerprint = fingerprint_hash.hexdigest()

    if upload_fingerprint != st.session_state.pdf_upload_fingerprint:
        # Do not leave a previously uploaded PDF active if the new upload fails.
        st.session_state.pdf_documents = []
        st.session_state.pdf_embeddings = None
        st.session_state.pdf_upload_fingerprint = None
        try:
            with st.spinner("Alchie is reading your PDF and preparing it for chat..."):
                chunk_count = process_pdfs(uploaded_files)
            st.session_state.pdf_upload_fingerprint = upload_fingerprint
            if chunk_count:
                st.success(f"{len(uploaded_files)} PDF file(s) ready · {chunk_count} text sections extracted.")
            else:
                st.warning("PDF se selectable text nahi mila. Agar PDF scanned hai, to OCR required hoga.")
        except Exception as exc:
            st.error(f"PDF processing failed: {exc}")

    if st.session_state.pdf_documents:
        if st.button("✨ Summarize uploaded PDF", key="summarize_uploaded_pdf", type="primary"):
            st.session_state.pending_prompt = "Please summarize the uploaded PDF in detail. Give me an overview, important topics, key points, and conclusion."
            st.rerun()
        st.caption(f"Ready for questions · {len(st.session_state.pdf_documents)} extracted text sections")
        if st.button("Remove attached PDF(s)", key="remove_attached_pdfs"):
            st.session_state.pending_pdf_clear = True
            st.rerun()

# Streamlit pins chat_input to the bottom of the main app area.
typed_prompt = st.chat_input(f"Message Alchie in {active_mode}...")
prompt = st.session_state.pending_prompt or typed_prompt
st.session_state.pending_prompt = None

if prompt and prompt.strip():
    prompt = prompt.strip()
    previous_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})

    try:
        with st.spinner("Alchie is thinking..."):
            answer, sources = generate_response(
                prompt,
                active_mode,
                previous_history,
            )
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
    except Exception as exc:
        error_text = f"I couldn't complete that request.\n\n**Details:** {exc}"
        st.session_state.messages.append({
            "role": "assistant",
            "content": error_text,
            "sources": [],
        })
    st.rerun()


# ============================================================
# 17. FOOTER
# ============================================================
st.markdown(
    '<div class="footer">✦ Alchie GenX · Your Personal AI Workspace<br>'
    'Powered by Groq · MiniLM · FAISS · Retrieval Augmented Generation</div>',
    unsafe_allow_html=True,
)
