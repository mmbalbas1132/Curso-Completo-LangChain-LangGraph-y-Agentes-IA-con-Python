# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Versión comentada de setup_rag.py (proyecto helpdesk_system, Tema 4).
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (setup_rag.py) va marcado con "MEJORA n" y se resume en las
# SUGERENCIAS del final. El original no se modifica.
#
# Este script PREPARA la base de conocimiento del RAG: lee los .md de
# docs/, los divide en fragmentos (chunks), calcula sus embeddings con
# OpenAI y los guarda en una base vectorial Chroma (chroma_db/). La app
# (1.5) también usa su clase DocumentProcessor.
#
# - hashlib: calcula un resumen (hash) del texto para darle un id.
# - List (typing): "lista de", para anotar tipos.
# - Path (pathlib): rutas de archivos como objetos.
# - DirectoryLoader, TextLoader: cargan todos los archivos de una
#   carpeta que cumplan un patrón, cada uno como un Document.
#   Ojo: la documentación oficial indica que los cargadores de
#   langchain_community "should no longer be used" (ver SUGERENCIAS).
# - Chroma: base de datos vectorial. MEJORA 1: se importa de
#   langchain_chroma, su paquete propio.
# - OpenAIEmbeddings: convierte texto en vectores con un modelo de
#   OpenAI. DeepSeek no ofrece embeddings, por eso se mantiene OpenAI.
# - RecursiveCharacterTextSplitter: divide textos largos en fragmentos.
#   MEJORA 1: en LangChain 1.x se importa de langchain_text_splitters;
#   "from langchain.text_splitter import ..." del original da
#   ModuleNotFoundError con las versiones instaladas (comprobado).
# - Document: el objeto de LangChain con page_content y metadata.
# - load_dotenv: carga las claves del archivo .env.
# ============================================================
import hashlib
from typing import List
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
# Chroma desde su paquete propio (langchain-chroma); la clase de langchain_community está obsoleta.
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
# En LangChain 1.x el divisor está en langchain_text_splitters (langchain.text_splitter ya no existe).
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dotenv import load_dotenv

# Registra config -> 1.1_config_limpio.py (ver modulos_limpios.py); se importan solo las constantes usadas.
# ============================================================
# BLOQUE 1 — CONFIGURACIÓN Y CLAVES
# ------------------------------------------------------------
# MEJORA 2: "import modulos_limpios" hace que "config" sea
# 1.1_config_limpio.py (los nombres que empiezan por número no se
# pueden importar directamente). Además se importan solo las
# constantes que se usan, en lugar de "from config import *": así se
# ve de dónde sale cada nombre.
#
# load_dotenv() (paquete python-dotenv) lee el archivo .env y carga sus
# variables (por ejemplo, OPENAI_API_KEY) como variables de entorno del
# proceso. Busca el .env empezando por la carpeta de este script y
# subiendo de carpeta en carpeta, así que encuentra el de la raíz del
# curso. No sobrescribe variables que ya estén definidas en el sistema.
# Va antes de crear modelos o clientes, porque estos leen la clave al
# crearse. (El original no lo tenía: se añade por la regla de claves.)
# Este script es ejecutable y crea OpenAIEmbeddings, por eso lo lleva.
# La app (1.5) importa este módulo, y con él el .env queda cargado.
# ============================================================
import modulos_limpios
from config import CHROMADB_PATH, DOCS_PATH, EMBEDDINGS_MODEL

# Carga las claves del .env de la raíz del curso (debe ir antes de crear modelos).
load_dotenv()

# ============================================================
# BLOQUE 2 — CLASE DocumentProcessor: CONSTRUCTOR
# ------------------------------------------------------------
# MEJORA 3: los valores por defecto del original eran "docs" y
# "./chroma_db", relativos a la carpeta DESDE LA QUE se lanza el
# programa. La app crea DocumentProcessor() sin argumentos, así que
# lanzada desde otra carpeta buscaba la base en el sitio equivocado.
# Ahora los valores por defecto son las rutas de config (con RAIZ).
#
# RecursiveCharacterTextSplitter:
# - chunk_size=1000: tamaño máximo de cada fragmento, medido con
#   length_function (len = número de caracteres).
# - chunk_overlap=200: solapamiento entre fragmentos consecutivos, para
#   no perder el contexto en los cortes.
# - separators: por dónde intenta cortar, en orden de preferencia:
#   párrafos, líneas, frases, comas, palabras y, en último caso, letras.
# ============================================================
class DocumentProcessor:
    """Procesador de documentos para el sistema RAG."""

    # Por defecto, las rutas de config (calculadas desde RAIZ), no carpetas relativas al directorio actual.
    def __init__(self, docs_path: str = DOCS_PATH, chroma_path: str = CHROMADB_PATH):
        self.docs_path = Path(docs_path)
        self.chroma_path = Path(chroma_path)
        self.embeddings = OpenAIEmbeddings(model=EMBEDDINGS_MODEL)
        # Fragmentos de hasta 1000 caracteres con 200 de solapamiento; corta primero por párrafos.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )

# ============================================================
# BLOQUE 3 — CARGAR LOS DOCUMENTOS
# ------------------------------------------------------------
# DirectoryLoader recorre docs_path y carga los archivos que cumplen
# glob="*.md" con TextLoader (encoding utf-8). Cada Document trae en
# metadata["source"] la ruta del archivo (comprobado al ejecutar).
# Después se añaden metadatos propios: filename (nombre sin extensión),
# doc_type (ver _get_doc_type) y doc_id (ver _generate_doc_id).
# ============================================================
    def load_documents(self) -> List[Document]:
        """Carga documentos markdown del directorio docs."""
        print(f"📚 Cargando documentos desde {self.docs_path}")

        # Cargar archivos markdown
        loader = DirectoryLoader(
            str(self.docs_path),
            glob="*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )

        documents = loader.load()

        # Enriquecer metadatos
        for doc in documents:
            filename = Path(doc.metadata["source"]).stem
            doc.metadata.update({
                "filename": filename,
                "doc_type": self._get_doc_type(filename),
                "doc_id": self._generate_doc_id(doc.page_content)
            })

        print(f"✅ Cargados {len(documents)} documentos")
        return documents

# ============================================================
# BLOQUE 4 — TIPO DE DOCUMENTO E ID
# ------------------------------------------------------------
# _get_doc_type clasifica por el nombre del archivo.
# MEJORA 4: el original buscaba "troubleshooting" en el nombre, pero
# el archivo se llama guia_resolucion_problemas.md: quedaba como
# "general" (comprobado en una copia de chroma_db). Ahora también se
# reconoce "resolucion". Ojo: la base chroma_db actual se creó antes de
# esta mejora; el tipo correcto aparece al reconstruirla.
#
# _generate_doc_id: md5 del contenido, recortado a 8 caracteres hex.
# El mismo texto da siempre el mismo id.
# ============================================================
    def _get_doc_type(self, filename: str) -> str:
        """Determina el tipo de documento basado en el nombre."""
        if "faq" in filename.lower():
            return "faq"
        elif "manual" in filename.lower():
            return "manual"
        # También reconoce el nombre en español (guia_resolucion_problemas.md).
        elif "troubleshooting" in filename.lower() or "resolucion" in filename.lower():
            return "troubleshooting"
        else:
            return "general"

    def _generate_doc_id(self, content: str) -> str:
        """Genera un ID único para el documento."""
        return hashlib.md5(content.encode()).hexdigest()[:8]

# ============================================================
# BLOQUE 5 — DIVIDIR EN CHUNKS
# ------------------------------------------------------------
# split_documents divide cada Document en fragmentos y conserva sus
# metadatos. Se añade chunk_id (posición global) y chunk_size
# (caracteres). Con los tres .md actuales salen 7 chunks (comprobado).
# ============================================================
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Divide documentos en chunks más pequeños."""
        print("✂️  Dividiendo documentos en chunks...")

        chunks = self.text_splitter.split_documents(documents)

        # Agregar metadatos de chunk
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "chunk_id": i,
                "chunk_size": len(chunk.page_content)
            })

        print(f"✅ Creados {len(chunks)} chunks")
        return chunks

# ============================================================
# BLOQUE 6 — CREAR LA BASE VECTORIAL
# ------------------------------------------------------------
# Chroma.from_documents calcula el embedding de cada chunk y lo guarda
# en persist_directory, dentro de la colección "helpdesk_knowledge".
#
# MEJORA 5: el original BORRABA la carpeta (shutil.rmtree) antes de
# recrearla. Si la base ya estaba abierta en el mismo proceso (en la
# app, el helpdesk la abre al arrancar), Chroma fallaba al recrearla con
# "attempt to write a readonly database" (comprobado). Ahora se vacía
# la colección con delete_collection() y se vuelve a crear.
# ============================================================
    def create_vectorstore(self, documents: List[Document]) -> Chroma:
        """Crea el vectorstore con ChromaDB."""
        print("🔄 Creando vectorstore con ChromaDB...")

        # Limpiar directorio anterior si existe
        # Se vacía la colección en vez de borrar la carpeta: con la base abierta, borrarla hace fallar a Chroma.
        if self.chroma_path.exists():
            Chroma(
                persist_directory=str(self.chroma_path),
                embedding_function=self.embeddings,
                collection_name="helpdesk_knowledge"
            ).delete_collection()

        # Crear vectorstore
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.chroma_path),
            collection_name="helpdesk_knowledge"
        )

        print(f"✅ Vectorstore creado en {self.chroma_path}")
        print(f"📊 Total de vectores: {len(documents)}")

        return vectorstore

# ============================================================
# BLOQUE 7 — CARGAR UNA BASE EXISTENTE
# ------------------------------------------------------------
# Abre la colección guardada sin recalcular embeddings. Si la carpeta
# no existe, lanza FileNotFoundError.
# ============================================================
    def load_existing_vectorstore(self) -> Chroma:
        """Carga vectorstore existente."""
        if not self.chroma_path.exists():
            raise FileNotFoundError(f"Vectorstore no encontrado en {self.chroma_path}")

        vectorstore = Chroma(
            persist_directory=str(self.chroma_path),
            embedding_function=self.embeddings,
            collection_name="helpdesk_knowledge"
        )

        return vectorstore

# ============================================================
# BLOQUE 8 — PREPARAR EL SISTEMA COMPLETO
# ------------------------------------------------------------
# Si la base existe y no se fuerza la reconstrucción, la carga. Si no:
# cargar -> dividir -> crear base vectorial. Devuelve None si docs/ no
# tiene documentos.
# ============================================================
    def setup_rag_system(self, force_rebuild: bool = False):
        """Configura el sistema RAG completo."""
        print("🚀 Configurando sistema RAG...")

        # Verificar si ya existe y no forzar rebuild
        if self.chroma_path.exists() and not force_rebuild:
            print("📦 Vectorstore existente encontrado")
            return self.load_existing_vectorstore()

        # Cargar y procesar documentos
        documents = self.load_documents()
        if not documents:
            print("⚠️  No se encontraron documentos para procesar")
            return None

        # Dividir documentos
        chunks = self.split_documents(documents)

        # Crear vectorstore
        vectorstore = self.create_vectorstore(chunks)

        print("✅ Sistema RAG configurado exitosamente")
        return vectorstore

# ============================================================
# BLOQUE 9 — BÚSQUEDA DE PRUEBA
# ------------------------------------------------------------
# similarity_search(query, k=3): los 3 fragmentos más parecidos a la
# consulta. Se muestran tipo, archivo y los primeros 200 caracteres.
# ============================================================
    def test_search(self, vectorstore: Chroma, query: str = "resetear contraseña"):
        """Prueba la funcionalidad de búsqueda."""
        print(f"\n🔍 Probando búsqueda: '{query}'")

        results = vectorstore.similarity_search(query, k=3)

        for i, doc in enumerate(results, 1):
            print(f"\n📄 Resultado {i}:")
            print(f"Tipo: {doc.metadata.get('doc_type', 'unknown')}")
            print(f"Archivo: {doc.metadata.get('filename', 'unknown')}")
            print(f"Contenido: {doc.page_content[:200]}...")

        return results


# ============================================================
# BLOQUE 10 — PROGRAMA PRINCIPAL
# ------------------------------------------------------------
# Reconstruye SIEMPRE la base (force_rebuild=True) y prueba cuatro
# búsquedas. Ojo: reconstruir llama a la API de embeddings de OpenAI
# (tiene coste) y sustituye chroma_db.
# Se ejecuta con: python Tema4/helpdesk_system/1.2_setup_rag_limpio.py
# ============================================================
def main():
    """Función principal para configurar RAG."""
    print("🎧 Configuración RAG - Helpdesk 2.0")
    print("=" * 40)

    # Configurar procesador
    processor = DocumentProcessor(docs_path=DOCS_PATH, chroma_path=CHROMADB_PATH)

    # Configurar sistema RAG
    vectorstore = processor.setup_rag_system(force_rebuild=True)

    if vectorstore:
        # Probar búsquedas
        test_queries = [
            "resetear contraseña",
            "error 500",
            "cancelar suscripción",
            "aplicación lenta"
        ]

        for query in test_queries:
            processor.test_search(vectorstore, query)

    print("\n✅ Configuración completada")


if __name__ == "__main__":
    main()


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Imports compatibles con LangChain 1.x (langchain_text_splitters) y
#    Chroma desde langchain_chroma. APLICADO (MEJORA 1).
#
# 2) Importar solo las constantes usadas de config. APLICADO (MEJORA 2).
#
# 3) Rutas por defecto desde config, no relativas al directorio actual.
#    APLICADO (MEJORA 3).
#
# 4) Reconocer guia_resolucion_problemas como troubleshooting.
#    APLICADO (MEJORA 4).
#
# 5) Reconstruir la base sin borrar la carpeta. APLICADO (MEJORA 5).
#
# 6) Cargar el .env con load_dotenv(). YA APLICADO (regla de claves).
#
# 7) Evitar rutas absolutas: pathlib desde __file__. YA APLICADO (RAIZ,
#    en config).
#
# 8) Sustituir DirectoryLoader/TextLoader de langchain_community, que la
#    documentación desaconseja. No lo aplico: funcionan con las
#    versiones instaladas y la documentación consultada no indica un
#    sustituto directo.
#
# 9) La base chroma_db del repositorio sigue con doc_type "general" para
#    la guía de resolución: reconstruirla (tiene coste de embeddings).
#    No lo aplico; se hace con "Reconfigurar RAG" o con este script.
#
# Incoherencias comentarios/código: no se han detectado.
