import os
from typing import List
from openai import OpenAI
import faiss
import numpy as np
import nltk
nltk.download('punkt', quiet=True)
from nltk.tokenize import sent_tokenize

def semantic_chunk(text: str, chunk_size: int = 8, overlap: int = 2) -> List[str]:
	"""
	Split transcript into chunks of N sentences (default 8) with overlap (default 2).
	Each chunk is a string joining chunk_size sentences, with overlap between chunks.
	"""
	sentences = sent_tokenize(text)
	chunks = []
	i = 0
	while i < len(sentences):
		chunk = " ".join(sentences[i:i+chunk_size])
		chunks.append(chunk)
		i += chunk_size - overlap
	return chunks

def embed_chunks(chunks: List[str], openai_api_key: str) -> List[List[float]]:
	"""Embed each chunk using OpenAI text-embedding-ada-002."""
	client = OpenAI(api_key=openai_api_key)
	embeddings = []
	for chunk in chunks:
		response = client.embeddings.create(
			model="text-embedding-ada-002",
			input=chunk
		)
		embeddings.append(response.data[0].embedding)
	return embeddings

def persist_to_faiss(chunks: List[str], embeddings: List[List[float]], session_id: str):
	"""
	Persist chunks and embeddings to FAISS index (local file).
	"""
	# Ensure 'index' folder exists
	os.makedirs("index", exist_ok=True)
	dim = len(embeddings[0])
	index = faiss.IndexFlatL2(dim)
	vectors = np.array(embeddings).astype('float32')
	index.add(vectors)
	faiss.write_index(index, f"index/{session_id}_faiss.index")
	# Save chunks as text for lookup
	with open(f"index/{session_id}_chunks.txt", "w", encoding="utf-8") as f:
		for chunk in chunks:
			f.write(chunk + "\n---\n")
