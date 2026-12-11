# Centralized configuration for AMS agent. Reads config/*.config from the project root.
# Keep API secrets in .env file and load them using python-dotenv.

import configparser
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "config"
load_dotenv(BASE_DIR / ".env")

def read_config(filename: str) -> configparser.ConfigParser:
    """Read a configuration file and return a ConfigParser object."""
    config_path = CONFIG_DIR / filename
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file {filename} not found in {CONFIG_DIR}")
    
    config = configparser.ConfigParser()
    config.read(config_path)
    return config

project = read_config("project.config")
rag = read_config("rag.config")
categories = read_config("categories.config")

RUNBOOK_PATH = BASE_DIR / project.get("Paths", "runbook_path", fallback="runbooks")
DB_PATH = BASE_DIR / project.get("Paths", "vector_db_path", fallback="db")
COLLECTION_NAME = project.get("Database", "collection_name", fallback="incident_resolver_collection")
LLM_PROVIDER = project.get("LLM", "provider", fallback="openai")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = project.get("LLM", "model", fallback="gpt-4")
EMBEDDING_MODEL = project.get("LLM", "embedding_model", fallback="text-embedding-ada-002")
TEMPERATURE = project.getfloat("LLM", "temperature", fallback=0.7)

CHUNK_SIZE = rag.getint("chunking", "chunk_size", fallback=1000)
CHUNK_OVERLAP = rag.getint("chunking", "chunk_overlap", fallback=200)
TOP_K_RESULTS = rag.getint("retrieval", "top_k_results", fallback=5)
MIN_RELEVANCE_SCORE = rag.getfloat("retrieval", "min_relevance_score", fallback=0.5)
ENABLE_CATEGORY_VALIDATION = rag.getboolean("workflow", "require_category_match", fallback=True)
ENABLE_HUMAN_ESCALATION = rag.getboolean("workflow", "human_escalation", fallback=True)


if CHUNK_SIZE <= 0 or not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("Invalid chunking configuration: chunk_size must be > 0 and 0 <= chunk_overlap < chunk_size.")

if TOP_K_RESULTS <= 0 or not 0 <= MIN_RELEVANCE_SCORE <= 1:
    raise ValueError("Invalid retrieval configuration: top_k_results must be > 0 and 0 <= min_relevance_score <= 1.")

if LLM_PROVIDER not in ["openai"]:
    raise ValueError(f"Unsupported LLM provider: {LLM_PROVIDER}. Supported providers are: openai.")

INCIDENT_CATEGORIES = {
    section: {
        "name": categories.get(section, "name"),
        "description": categories.get(section, "description"),
        "examples": [example.strip() for example in categories.get(section, "examples").splitlines() if example.strip()]
    }
    for section in categories.sections()
}
if not INCIDENT_CATEGORIES:
    raise ValueError("No incident categories defined in categories.config. Please define at least one category.")