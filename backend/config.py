"""Configuration for the LLM Council."""

import os
from dotenv import load_dotenv

load_dotenv()

# NVIDIA NIM API key
NIM_API_KEY = os.getenv("NIM_API_KEY")

# NVIDIA NIM API base URL
NIM_API_BASE_URL = os.getenv("NIM_API_BASE_URL", "https://api.nim.nvidia.com/v1/models")

# Council members - list of NIM model identifiers
COUNCIL_MODELS = [
    "llama-3.1-nemotron-ultra-253b-v1",
    "nv-anthropic-claude-3-sonnet",
    "qwen3-next-80b-a3b-instruct",
    "deepseek-v3.1"
]

# Chairman model - synthesizes final response
CHAIRMAN_MODEL = "llama-3.1-nemotron-ultra-253b-v1"

# Data directory for conversation storage
DATA_DIR = "data/conversations"