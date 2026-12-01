from pathlib import Path

# Raíz del curso calculada desde la ubicación de este script (helpdesk_system/ -> Tema4/ -> raíz):
# funciona igual lo ejecutes desde PyCharm, la terminal o Claude Code.
RAIZ = Path(__file__).resolve().parent.parent.parent

# Rutas del proyecto, construidas desde RAIZ (los demás módulos las importan de aquí).
CHROMADB_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "chroma_db")
DOCS_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "docs")
# Modelo de embeddings de OpenAI (DeepSeek no ofrece embeddings): debe ser el mismo con el que se creó chroma_db.
EMBEDDINGS_MODEL = "text-embedding-3-large"
# Base SQLite donde el checkpointer guarda el estado de cada ticket.
HELPDESK_DB_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "helpdesk.db")
# Confianza del RAG por encima de la cual se responde sin escalar si el modelo no decide.
UMBRAL_CONFIANZA = 0.6
