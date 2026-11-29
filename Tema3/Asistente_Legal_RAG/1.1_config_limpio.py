# Configuración de modelos
# Modelos de OpenAI: embeddings, reescritura de consultas y respuesta final (se usan en rag_system.py).
EMBEDDING_MODEL = "text-embedding-3-large"
QUERY_MODEL = "gpt-4o-mini"
GENERATION_MODEL = "gpt-4o"

# Configuración del vector store
# Base Chroma en Tema3/chroma_db (la misma que crean 3.6 y 1.3), calculada desde RAIZ.
from pathlib import Path
# Raíz del curso calculada desde la ubicación de este script (Asistente_Legal_RAG/ -> Tema3/ -> raíz):
# funciona igual lo ejecutes desde PyCharm, la terminal o Claude Code.
RAIZ = Path(__file__).resolve().parent.parent.parent
CHROMA_DB_PATH = str(RAIZ / "Tema3" / "chroma_db")

# Configuración del retriever
# MMR: SEARCH_K = fragmentos finales; MMR_FETCH_K = candidatos previos;
# MMR_DIVERSITY_LAMBDA: 0 = máxima diversidad, 1 = mínima.
SEARCH_TYPE = "mmr"
MMR_DIVERSITY_LAMBDA = 0.7
MMR_FETCH_K = 20
SEARCH_K = 2

# Configuracion alternativa para retriever hibrido
# Activa el retriever híbrido. SIMILARITY_THRESHOLD se pasa a EnsembleRetriever,
# que no tiene ese parámetro: se ignora.
ENABLE_HYBRID_SEARCH = True
SIMILARITY_THRESHOLD = 0.70