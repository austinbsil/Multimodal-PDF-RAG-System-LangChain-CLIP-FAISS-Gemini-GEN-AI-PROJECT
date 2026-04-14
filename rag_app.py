import streamlit as st
import fitz
from langchain_core.documents import Document
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
from PIL import Image
import torch
import numpy as np
from langchain_core.messages import HumanMessage
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import base64
import io

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(page_title="Multimodal PDF RAG", page_icon="📄", layout="centered")

st.title("📄 Multimodal PDF RAG")
st.caption("Upload a PDF and ask questions about its text and images.")

# ─── Sidebar: Settings ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    google_api_key = st.text_input("Google API Key", type="password",
                                   help="Required for Gemini (LLM responses).")
    use_ollama = st.checkbox("Use local Ollama (gemma3:1b) instead", value=False)
    top_k = st.slider("Top-K retrieval chunks", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown("**Model info**")
    st.markdown("- Embeddings: `CLIP ViT-B/32`")
    st.markdown("- LLM: Gemini 2.5 Flash / Ollama")

# ─── Load CLIP once ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading CLIP model…")
def load_clip():
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor, tokenizer

clip_model, clip_processor, clip_tokenizer = load_clip()

# ─── Embedding helpers ───────────────────────────────────────────────────────
def embed_image(pil_image: Image.Image):
    inputs = clip_processor(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().cpu().numpy()

def embed_text(text: str):
    inputs = clip_tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=77, padding=True)
    with torch.no_grad():
        outputs = clip_model.text_model(**inputs)
        pooled = outputs.last_hidden_state[:, 0, :]
        projected = clip_model.text_projection(pooled)
    projected = projected / projected.norm(dim=-1, keepdim=True)
    return projected.squeeze().cpu().numpy()

# ─── PDF Processing ───────────────────────────────────────────────────────────
def process_pdf(pdf_bytes: bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_docs, all_embeddings, image_data_store = [], [], {}
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    progress = st.progress(0, text="Processing PDF…")
    total_pages = len(doc)

    for i, page in enumerate(doc):
        progress.progress((i + 1) / total_pages, text=f"Processing page {i+1}/{total_pages}…")

        # Text
        text = page.get_text()
        if text.strip():
            temp_doc = Document(page_content=text, metadata={"page": i, "type": "text"})
            for chunk in splitter.split_documents([temp_doc]):
                all_embeddings.append(embed_text(chunk.page_content))
                all_docs.append(chunk)

        # Images
        for img_index, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                pil_image = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                image_id = f"page_{i}_img_{img_index}"

                buf = io.BytesIO()
                pil_image.save(buf, format="PNG")
                image_data_store[image_id] = base64.b64encode(buf.getvalue()).decode()

                all_embeddings.append(embed_image(pil_image))
                all_docs.append(Document(
                    page_content=f"[Image: {image_id}]",
                    metadata={"page": i, "type": "image", "image_id": image_id}
                ))
            except Exception:
                continue

    doc.close()
    progress.empty()

    embeddings_array = np.array(all_embeddings)
    vector_store = FAISS.from_embeddings(
        text_embeddings=[(d.page_content, e) for d, e in zip(all_docs, embeddings_array)],
        embedding=None,
        metadatas=[d.metadata for d in all_docs]
    )
    return vector_store, image_data_store, len(all_docs)

# ─── RAG pipeline ─────────────────────────────────────────────────────────────
def retrieve(query, vector_store, k=5):
    return vector_store.similarity_search_by_vector(embed_text(query), k=k)

def build_message(query, docs, image_data_store):
    content = [{"type": "text", "text": f"Question: {query}\n\nContext:\n"}]
    text_docs  = [d for d in docs if d.metadata.get("type") == "text"]
    image_docs = [d for d in docs if d.metadata.get("type") == "image"]

    if text_docs:
        ctx = "\n\n".join(f"[Page {d.metadata['page']}]: {d.page_content}" for d in text_docs)
        content.append({"type": "text", "text": f"Text excerpts:\n{ctx}\n"})

    for doc in image_docs:
        iid = doc.metadata.get("image_id")
        if iid and iid in image_data_store:
            content.append({"type": "text", "text": f"\n[Image from page {doc.metadata['page']}]:\n"})
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_data_store[iid]}"}})

    content.append({"type": "text", "text": "\n\nPlease answer the question based on the provided context."})
    return HumanMessage(content=content)

def get_llm(use_ollama, api_key):
    if use_ollama:
        return ChatOllama(model="gemma3:1b", temperature=0)
    if not api_key:
        st.error("Please enter your Google API Key in the sidebar.")
        st.stop()
    os.environ["GOOGLE_API_KEY"] = api_key
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# ─── Main UI ──────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    file_key = uploaded_file.name + str(uploaded_file.size)

    if st.session_state.get("file_key") != file_key:
        with st.spinner("Indexing PDF…"):
            vs, ids, n_chunks = process_pdf(uploaded_file.read())
        st.session_state.vector_store = vs
        st.session_state.image_data_store = ids
        st.session_state.file_key = file_key
        st.session_state.messages = []
        st.success(f"✅ Indexed **{n_chunks}** chunks from *{uploaded_file.name}*")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if query := st.chat_input("Ask a question about the PDF…",
                           disabled="vector_store" not in st.session_state):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            docs = retrieve(query, st.session_state.vector_store, k=top_k)
            message = build_message(query, docs, st.session_state.image_data_store)
            llm = get_llm(use_ollama, google_api_key)
            answer = llm.invoke([message]).content

        st.markdown(answer)

        with st.expander(f"📚 Retrieved {len(docs)} chunks"):
            for d in docs:
                dtype = d.metadata.get("type", "?")
                page  = d.metadata.get("page", "?")
                if dtype == "text":
                    st.markdown(f"**Page {page} (text):** {d.page_content[:200]}…")
                else:
                    iid = d.metadata.get("image_id", "")
                    st.markdown(f"**Page {page} (image):** `{iid}`")

    st.session_state.messages.append({"role": "assistant", "content": answer})

elif "vector_store" not in st.session_state:
    st.info("⬆️ Upload a PDF above to get started.")
