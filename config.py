import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "openai/gpt-oss-120b"

# --- Conversational memory ---
# Small, fast model used only to condense (history + question) into one standalone search query.
REWRITE_MODEL = "openai/gpt-oss-20b"
REWRITE_HISTORY_TURNS = 2        # prior exchanges (user+assistant pairs) shown to the rewriter
REWRITE_ASSISTANT_CHARS = 300    # assistant replies are truncated to this many characters
REWRITE_TIMEOUT_S = 10           # seconds before the rewrite call is abandoned (falls back)
REWRITE_MAX_CHARS = 300          # rewrites longer than this are treated as unusable (falls back)
GENERATOR_HISTORY_TURNS = 3      # prior exchanges passed to the generator LLM

# --- Embeddings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Vector store ---
CHROMA_COLLECTION = "activitiesbot"
CHROMA_PATH = "./chroma_db"

# --- Retrieval ---
N_RESULTS = 5

# --- Documents ---
DOCS_PATH = "./docs-clean"
