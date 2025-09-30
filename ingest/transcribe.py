import os
from typing import List
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

def transcribe_chunks(chunk_paths: List[str]) -> str:
	"""
	Transcribe audio chunks using OpenAI Whisper API (v1.x) and stitch results.
	Args:
		chunk_paths: List of audio file paths.
	Returns:
		Full transcript as a string.
	"""
	openai_api_key = os.getenv("OPENAI_API_KEY")
	if not openai_api_key:
		raise ValueError("OPENAI_API_KEY not found in environment.")
	client = OpenAI(api_key=openai_api_key)
	transcripts = []
	for path in chunk_paths:
		with open(path, "rb") as audio_file:
			response = client.audio.transcriptions.create(
				model="whisper-1",
				file=audio_file
			)
			transcripts.append(response.text)
	return "\n".join(transcripts)
