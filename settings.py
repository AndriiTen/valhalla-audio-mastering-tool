"""Valhalla - Configuration"""
import os

# Database (Set via environment or update here)
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql://music_user:music_password@localhost:5433/music_benchmarks')

# Server
SERVER_HOST = os.getenv('SERVER_HOST', '0.0.0.0')
SERVER_PORT = int(os.getenv('SERVER_PORT', 5001))

# Optional: LLM API keys
HUGGINGFACE_TOKEN = os.getenv('HUGGINGFACE_TOKEN', '')
OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')

DATABASE_PASSWORD = os.getenv('DATABASE_PASSWORD', 'music_password')