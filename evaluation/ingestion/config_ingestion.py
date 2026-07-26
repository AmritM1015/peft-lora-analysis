import os
# from dotenv import load_dotenv

# load_dotenv()

# ---------------------------------------
# Chunking
# ---------------------------------------
CHUNK_SIZE = 500
OVERLAP = 100

# ---------------------------------------
# Embeddings
# ---------------------------------------
EMBEDDING_MODEL_NAME = "deepseek-embedding"  
# or "qwen2.5-1.5b-embedding"

# ---------------------------------------
# Raw data directory
# ---------------------------------------
RAW_DATA_DIR = os.path.abspath("data/raw")

# ---------------------------------------
# Vector DB config
# ---------------------------------------
# VECTOR_DB_CONFIG = {
#     "host": os.getenv("PGVECTOR_HOST", "localhost"),
#     "port": int(os.getenv("PGVECTOR_PORT", 5432)),
#     "user": os.getenv("PGVECTOR_USER", "postgres"),
#     "password": os.getenv("PGVECTOR_PASSWORD", "postgres"),
#     "database": os.getenv("PGVECTOR_DB", "rag_db"),
#     "collection": "course_material",
# }
QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION = "d2l_course_material"