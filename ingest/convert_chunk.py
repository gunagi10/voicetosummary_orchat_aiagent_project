import os
import subprocess
from typing import List, Tuple

def convert_audio(input_path: str, output_path: str, target_format: str = "m4a") -> None:
	"""Convert audio file to target format using ffmpeg."""
	cmd = [
		"ffmpeg", "-y", "-i", input_path, output_path
	]
	subprocess.run(cmd, check=True)

def get_audio_duration(input_path: str) -> float:
	"""Get audio duration in seconds using ffprobe."""
	cmd = [
		"ffprobe", "-v", "error", "-show_entries",
		"format=duration", "-of",
		"default=noprint_wrappers=1:nokey=1", input_path
	]
	result = subprocess.run(cmd, capture_output=True, text=True)
	return float(result.stdout.strip())

def chunk_audio(input_path: str, chunk_size_mb: int = 25, overlap_sec: int = 2) -> List[Tuple[str, int, int]]:
	"""
	Chunk audio file into segments of chunk_size_mb with overlap.
	Returns list of (chunk_path, start_sec, end_sec)
	"""
	# Get file size and duration
	file_size = os.path.getsize(input_path) / (1024 * 1024)  # MB
	duration = get_audio_duration(input_path)
	if file_size <= chunk_size_mb:
		return [(input_path, 0, int(duration))]

	# Estimate chunk duration
	num_chunks = int(file_size // chunk_size_mb) + 1
	chunk_duration = duration / num_chunks
	chunks = []
	for i in range(num_chunks):
		start = max(0, int(i * chunk_duration - overlap_sec if i > 0 else 0))
		end = min(int(duration), int((i + 1) * chunk_duration + overlap_sec))
		chunk_path = f"{os.path.splitext(input_path)[0]}_chunk{i}.m4a"
		cmd = [
			"ffmpeg", "-y", "-i", input_path,
			"-ss", str(start), "-to", str(end),
			"-c", "copy", chunk_path
		]
		subprocess.run(cmd, check=True)
		chunks.append((chunk_path, start, end))
	return chunks
