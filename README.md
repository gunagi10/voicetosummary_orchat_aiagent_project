
# Voice-to-Notes AI Agent
Inspired through my day-to-day problem. I was just thinking, wouldn't it be nice to be able to have an Agent that can summarize the voice notes we have. And I am loving the result!

## Overview
Upload and transcribe voice notes, index for semantic search, chat over transcripts, generate summaries, and export all results.

## Features
- Upload multiple audio files (m4a, mp3, wav, aac, ogg)
- Automatic audio conversion and chunking
- Transcription using OpenAI Whisper
- Sentence-based chunking with overlap for RAG
- Semantic search & Q&A (vector search + GPT)
- Conversational chat interface with memory
- Markdown summary generation
- Download transcript, summary, and chat log

## Requirements
- Python 3.8+
- ffmpeg (must be installed and on your PATH)
- OpenAI API key

## Setup
1. Clone this repository
2. Create a virtual environment and Install Python dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate
   pip install -r requirements.txt
   ```
3. Install ffmpeg (system dependency):
   - Windows: [Download ffmpeg](https://ffmpeg.org/download.html) and add to PATH
   - Mac: `brew install ffmpeg`
   - Linux: `sudo apt install ffmpeg`
4. Copy `.env.example` to `.env` and set your `OPENAI_API_KEY`
5. Run the app:
   ```bash
   streamlit run app_streamlit.py
   ```

## Folder Structure
- `ingest/` - audio conversion, chunking, transcription
- `rag/` - chunking, embedding, retrieval, Q&A
- `summarize/` - transcript summarization
- `data/` - transcripts and artifacts
- `index/` - FAISS index and chunk files



## How to Use

1. **Start the App**
   - Run `streamlit run app_streamlit.py` in your terminal.

2. **Upload Audio Files**
   - Use the sidebar to upload one or more audio files (m4a, mp3, wav, aac, ogg).

3. **Transcribe & Chunk Audio**
   - Click the "Transcribe & Chunk Audio" button to process your uploads.
   - Large files will be split into chunks automatically.

4. **Preview Transcript**
   - View a preview of the combined transcript in the main app window (To access combined raw transcript go to data/transcripts folder).

5. **Index Transcript for Q&A**
   - Click "Index Transcript for Q&A" to enable semantic search and question answering.

6. **Ask Questions**
   - Enter your question in the provided chat box and click "Send" to get answers based on your transcript.

7. **Generate Summary**
   - Click "Generate Summary" to create a summary of your transcript.

8. **Download Results**
   - Use the download buttons to save your summary and chat history to your computer.

## Explanation of Workflow & Folder Usage

1. **Upload Audio Files**
   - Files are uploaded via the app and saved to `data/uploads/<session_id>/`.

2. **Audio Chunking**
   - Large audio files (>25MB) are split into smaller chunks.
   - Chunks are stored in `data/audio_chunks/<session_id>/`.

3. **Transcription**
   - All chunks (or original files if small) are transcribed.
   - Transcripts are combined and saved to `data/transcripts/<session_id>/combined_transcript.txt`.

4. **Indexing for Q&A (RAG/FAISS)**
   - When you click "Index Transcript for Q&A", the transcript is split into semantic text chunks.
   - Chunks and their vector embeddings are saved to `index/<session_id>_chunks.txt` and `index/<session_id>_faiss.index`.

5. **Q&A and Summary Generation**
   - You can ask questions about your transcript (using the FAISS index and OpenAI).
   - You can generate a summary of the transcript.

6. **Downloads**
   - Download transcript, summary, and chat history from the app interface.

### Folder Summary
- `data/uploads/` — Raw uploaded audio files
- `data/audio_chunks/` — Audio chunks (if needed)
- `data/transcripts/` — Combined transcript text
- `index/` — Text chunks and FAISS index for semantic search

## Artifacts
- `combined_transcript.txt` — Full raw transcript in `data/transcripts` subfolder.
- `summary_report.md` and `chat_history.jsonl` — Downloaded via the app (saved to your local download folder).