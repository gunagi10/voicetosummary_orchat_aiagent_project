import faiss
from ingest.convert_chunk import convert_audio, chunk_audio
from ingest.transcribe import transcribe_chunks
from rag.indexer import semantic_chunk, embed_chunks, persist_to_faiss
from summarize.summarize import summarize_transcript
from openai import OpenAI
import os
import streamlit as st
import time
import numpy as np

openai_api_key = os.getenv("OPENAI_API_KEY")

st.set_page_config(page_title="Voice-to-Notes AI Agent", layout="wide")

st.sidebar.header("Upload Audio Files")
st.sidebar.markdown("**Please upload files from the same meeting/topic for best results.**")
st.sidebar.markdown(":warning: If you upload files with the same name, they will be overwritten.")

# Sidebar file uploader
uploaded_files = st.sidebar.file_uploader(
    "Select audio files (m4a, mp3, wav, aac, ogg)",
    type=["m4a", "mp3", "wav", "aac", "ogg"],
    accept_multiple_files=True
)

st.title("Voice-to-Notes AI Agent")

# Create a session folder for this upload
session_id = st.session_state.get("session_id")
if not session_id:
    session_id = f"session_{int(time.time())}"
    st.session_state["session_id"] = session_id
session_folder = os.path.join("data", "uploads", session_id)
os.makedirs(session_folder, exist_ok=True)

if uploaded_files:
    st.success(f"{len(uploaded_files)} file(s) uploaded.")
    st.write(f"Files will be saved to: `{session_folder}`")
    for file in uploaded_files:
        file_path = os.path.join(session_folder, file.name)
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())
        st.write(f"Saved: {file.name}")
    st.write("Ready to transcribe and process your audio files.")
else:
    st.info("Upload your audio files to get started.")

st.markdown("---")
st.markdown("**Steps taken:**")
st.markdown("1. Upload audio files (same topic/meeting)")
st.markdown("2. Transcribe and chunk audio, then combine transcripts directly")
st.markdown("3. Semantic search & Q&A")
st.markdown("4. Generate summary button")
st.markdown("5. Download transcript & summary button")


# --- Transcription and Chunking Logic ---

if uploaded_files:
    st.success(f"{len(uploaded_files)} file(s) uploaded.")
    st.write(f"Files will be saved to: `{session_folder}`")
    for file in uploaded_files:
        file_path = os.path.join(session_folder, file.name)
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())
        st.write(f"Saved: {file.name}")
    st.write("Ready to transcribe and process your audio files.")

if uploaded_files and st.button("Transcribe & Chunk Audio"):
    st.info("Processing uploaded files. This may take a while...")
    all_chunk_paths = []
    chunk_folder = os.path.join("data", "audio_chunks", session_id)
    transcript_folder = os.path.join("data", "transcripts", session_id)
    os.makedirs(chunk_folder, exist_ok=True)
    os.makedirs(transcript_folder, exist_ok=True)
    for file in uploaded_files:
        file_path = os.path.join(session_folder, file.name)
        # Convert to m4a if not already
        base, ext = os.path.splitext(file_path)
        if ext.lower() != ".m4a":
            converted_path = base + ".m4a"
            convert_audio(file_path, converted_path)
            st.write(f"Converted {file.name} to m4a.")
        else:
            converted_path = file_path
        # Chunk audio
        chunks = chunk_audio(converted_path, chunk_size_mb=25, overlap_sec=2)
        chunk_paths = []
        for chunk_path, start, end in chunks:
            # Move chunk to chunk_folder
            chunk_name = os.path.basename(chunk_path)
            dest_path = os.path.join(chunk_folder, chunk_name)
            os.replace(chunk_path, dest_path)
            chunk_paths.append(dest_path)
            st.write(f"Chunk created: {chunk_name} ({start}s - {end}s)")
        all_chunk_paths.extend(chunk_paths)
    # Transcribe all chunks
    transcript = transcribe_chunks(all_chunk_paths)
    transcript_path = os.path.join(transcript_folder, "combined_transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)
    st.success("Transcription complete!")
    st.write(f"Transcript saved to: `{transcript_path}`")
    # Store transcript in session_state for persistence
    st.session_state["transcript_text"] = transcript
    st.session_state["transcript_path"] = transcript_path

# --- Transcript Preview, RAG Indexing, and Q&A ---
transcript_text = st.session_state.get("transcript_text")
transcript_path = st.session_state.get("transcript_path")
if transcript_text and transcript_path:
    st.markdown("**Transcript Preview:**")
    st.code(transcript_text[:500] + ("..." if len(transcript_text) > 500 else ""), language="text")

    # --- RAG Indexing ---
    st.markdown("---")
    st.markdown("### Semantic Search & Q&A")
    if st.button("Index Transcript for Q&A"):
        chunks = semantic_chunk(transcript_text, chunk_size=8, overlap=2)
        st.write(f"Transcript split into {len(chunks)} chunks.")
        embeddings = embed_chunks(chunks, openai_api_key)
        persist_to_faiss(chunks, embeddings, session_id)
        st.success("Transcript indexed for semantic search!")

    # Q&A interface (conversational)
    faiss_index_path = f"index/{session_id}_faiss.index"
    chunk_file_path = f"index/{session_id}_chunks.txt"
    if os.path.exists(faiss_index_path) and os.path.exists(chunk_file_path):
        st.markdown("#### Ask a question about your transcript:")
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []
        # Display chat history
        for i, (q, a) in enumerate(st.session_state["chat_history"]):
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Bot:** {a}")
        user_query = st.text_input("Enter your question", key="qa_input")
        if st.button("Send", key="qa_send") and user_query:

            # Load chunks
            with open(chunk_file_path, "r", encoding="utf-8") as f:
                chunks = [c.strip() for c in f.read().split("\n---\n") if c.strip()]
            # Embed query
            client = OpenAI(api_key=openai_api_key)
            response = client.embeddings.create(
                model="text-embedding-ada-002",
                input=user_query
            )
            query_vec = np.array(response.data[0].embedding, dtype="float32").reshape(1, -1)
            # Search FAISS
            index = faiss.read_index(faiss_index_path)
            D, I = index.search(query_vec, k=6)
            context = "\n\n".join([chunks[idx] for idx in I[0]])
            prompt = f"""You are a helpful assistant. Answer the user's question as comprehensively  and specific as possible while using only the context below. If the answer is not present, say you don't know.\n\nContext:\n{context}\n\nQuestion: {user_query}\nAnswer:"""
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            answer = resp.choices[0].message.content
            st.session_state["chat_history"].append((user_query, answer))
            st.rerun()

    # --- Summary Generation ---
    st.markdown("---")
    st.markdown("### Generate Summary Report")
    if "summary_text" not in st.session_state:
        st.session_state["summary_text"] = ""
    if st.button("Generate Summary"):
        summary = summarize_transcript(transcript_text)
        st.session_state["summary_text"] = summary
    if st.session_state["summary_text"]:
        st.markdown("**Summary Report:**")
        st.markdown(st.session_state["summary_text"])

    # --- Download Buttons ---
    st.markdown("---")
    st.markdown("### Download Artifacts")
    # Download summary
    if st.session_state["summary_text"]:
        st.download_button(
            label="Download Summary Report",
            data=st.session_state["summary_text"],
            file_name="summary_report.md",
            mime="text/markdown"
        )
    # Download chat history
    if st.session_state.get("chat_history"):
        import json
        chat_json = json.dumps([
            {"question": q, "answer": a} for q, a in st.session_state["chat_history"]
        ], indent=2)
        st.download_button(
            label="Download Chat History",
            data=chat_json,
            file_name="chat_history.jsonl",
            mime="application/json"
        )