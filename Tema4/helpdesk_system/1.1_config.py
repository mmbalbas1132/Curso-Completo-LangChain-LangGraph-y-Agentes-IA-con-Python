# ============================================================
# BLOQUE 0 — CONFIGURACIÓN CENTRAL DEL PROYECTO
# ------------------------------------------------------------
# Versión comentada de config.py (proyecto helpdesk_system, Tema 4).
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (config.py) va marcado con "MEJORA n" y se resume en las
# SUGERENCIAS del final. El original no se modifica.
# El modelo de chat del proyecto es DeepSeek (ChatDeepSeek); los
# embeddings siguen siendo de OpenAI, porque DeepSeek no los ofrece.
#
# config.py solo define CONSTANTES (nombres en MAYÚSCULAS por convenio)
# que importan los demás módulos: rutas, modelo de embeddings, base de
# datos de los tickets y umbral de confianza. No usa LangChain ni claves,
# así que no necesita load_dotenv().
#
# RUTAS: el original tenía rutas absolutas de Windows de otro equipo.
# Se sustituyen por rutas construidas con RAIZ, como
# exige la regla de rutas del curso.
#   Path(__file__)  -> ruta de este fichero .py
#   .resolve()      -> la convierte en ruta absoluta (resuelve ".." y
#                      enlaces simbólicos)
#   .parent         -> sube un nivel: la carpeta helpdesk_system/
#   .parent.parent  -> sube dos niveles: la carpeta Tema4/
#   .parent.parent.parent -> sube tres niveles: la raíz del curso
# Como no depende del directorio desde el que se lanza el script, los
# archivos se encuentran igual si lo ejecutas desde PyCharm, desde la
# terminal o desde Claude Code.
# Al ser el archivo de configuración, RAIZ y las rutas se definen AQUÍ
# y los demás módulos las importan (no recalculan RAIZ).
# ============================================================
from pathlib import Path

# Raíz del curso calculada desde la ubicación de este script (helpdesk_system/ -> Tema4/ -> raíz):
# funciona igual lo ejecutes desde PyCharm, la terminal o Claude Code.
RAIZ = Path(__file__).resolve().parent.parent.parent

# Rutas del proyecto, construidas desde RAIZ (los demás módulos las importan de aquí).
# str(...): Chroma y DirectoryLoader reciben las rutas como texto.
# CHROMADB_PATH: carpeta de la base vectorial (la crea setup_rag).
# DOCS_PATH: carpeta con los documentos .md de la base de conocimiento.
CHROMADB_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "chroma_db")
DOCS_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "docs")
# Modelo de embeddings de OpenAI (DeepSeek no ofrece embeddings): debe ser el mismo con el que se creó chroma_db.
# Ojo: si cambias el modelo de embeddings, hay que reconstruir chroma_db
# ("Reconfigurar RAG" en la app o ejecutar setup_rag): la base actual
# tiene vectores de 3072 dimensiones, los de text-embedding-3-large
# (comprobado en una copia de la base).
EMBEDDINGS_MODEL = "text-embedding-3-large"
# Base SQLite donde el checkpointer guarda el estado de cada ticket.
# MEJORA 1: en el original, graph.py abría "helpdesk.db" con una ruta
# relativa: el archivo se creaba en la carpeta desde la que se lanzaba
# la app (comprobado). Ahora la ruta sale de aquí, construida con RAIZ.
HELPDESK_DB_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "helpdesk.db")
# Confianza del RAG por encima de la cual se responde sin escalar si el modelo no decide.
# MEJORA 2: el original usaba 0.60 escrito a mano en graph.py, con ">="
# mientras su prompt decía ">0.6". Ahora es una constante y graph.py
# compara con ">", igual que el prompt.
UMBRAL_CONFIANZA = 0.6


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Evitar rutas absolutas: pathlib desde __file__. YA APLICADO (RAIZ).
#
# 2) Ruta de la base de tickets en la configuración (HELPDESK_DB_PATH).
#    APLICADO (MEJORA 1).
#
# 3) Umbral de confianza como constante coherente con el prompt.
#    APLICADO (MEJORA 2).
#
# 4) Llevar aquí también los nombres de los modelos de chat
#    ("deepseek-chat") y sus temperaturas, que siguen escritos en
#    rag_system.py y graph.py. No lo aplico (se mantienen junto a la
#    línea de OpenAI comentada, para poder volver atrás fácilmente).
#
# Incoherencias comentarios/código: no se han detectado.
