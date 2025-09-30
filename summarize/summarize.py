import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

def summarize_transcript(text: str, return_raw: bool = False):
	prompt = (
		"Summarize the entire transcript without omitting points. "
		"Use concise bullet points with clear explanations; organize by topics for easy navigation. "
		"use sparse emojis for section headers; output Markdown only."
	)
	resp = client.chat.completions.create(
		model="gpt-4.1-mini",
		messages=[
			{"role": "system", "content": "You write faithful, comprehensive summaries from provided text only."},
			{"role": "user", "content": f"{prompt}\n\nTRANSCRIPT:\n{text}"}
		],
		temperature=0.2,
	)
	summary = resp.choices[0].message.content
	if return_raw:
		return summary, resp
	return summary
from typing import List