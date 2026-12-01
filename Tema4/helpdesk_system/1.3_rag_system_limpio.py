# Chroma desde su paquete propio (langchain-chroma); la clase de langchain_community está obsoleta.
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
# En LangChain 1.x MultiQueryRetriever está en langchain_classic (langchain.retrievers ya no existe).
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from pathlib import Path
import logging
import re
import string
# from langchain_openai import ChatOpenAI
# Modelo de chat de DeepSeek en lugar de OpenAI (necesita DEEPSEEK_API_KEY en el .env).
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from typing import List, Dict, Any

# Registra config -> 1.1_config_limpio.py (ver modulos_limpios.py); se importan solo las constantes usadas.
import modulos_limpios
from config import CHROMADB_PATH, EMBEDDINGS_MODEL

# Palabras frecuentes que no indican el tema de la consulta: no cuentan para la confianza.
PALABRAS_VACIAS = {
    "tengo", "tiene", "puedo", "puede", "para", "como", "cómo", "esta", "este", "esto", "está",
    "estoy", "quiero", "necesito", "hacer", "sobre", "cuando", "donde", "dónde", "porque", "pero",
    "desde", "hasta", "entre", "todo", "toda", "algo", "nada", "mucho", "también", "ayuda"
}

class VectorRAGSystem:
    """Sistema RAG avanzado con ChromaDB y MultiQueryRetriever."""

    # Por defecto, la ruta de config (calculada desde RAIZ). Los embeddings siguen siendo de OpenAI.
    def __init__(self, chroma_path: str = CHROMADB_PATH):
        self.chroma_path = Path(chroma_path)
        self.embeddings = OpenAIEmbeddings(model=EMBEDDINGS_MODEL)
        # self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
        self.vectorstore = None
        self.retriever = None

        # Configurar logging para MultiQueryRetriever
        # Muestra las consultas generadas (el logger se llama como el módulo de langchain_classic).
        logging.basicConfig()
        logging.getLogger("langchain_classic.retrievers.multi_query").setLevel(logging.INFO)

        self._load_vectorstore()

    def _load_vectorstore(self):
        """Carga el vectorstore de ChromaDB."""
        try:
            if not self.chroma_path.exists():
                print(f"⚠️ Vectorstore no encontrado en {self.chroma_path}")
                return

            self.vectorstore = Chroma(
                persist_directory=str(self.chroma_path),
                embedding_function=self.embeddings,
                collection_name="helpdesk_knowledge"
            )

            # Crear MultiQueryRetriever
            # El modelo reescribe la consulta en varias versiones y se une lo recuperado con cada una.
            self.retriever = MultiQueryRetriever.from_llm(
                retriever=self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}  # Más documentos para mejor contexto
                ),
                llm=self.llm,
                prompt=self._get_multi_query_prompt()
            )

            print("✅ VectorRAGSystem inicializado correctamente")

        except Exception as e:
            print(f"❌ Error cargando vectorstore: {str(e)}")
            self.vectorstore = None
            self.retriever = None

    def _get_multi_query_prompt(self):
        """Prompt personalizado para MultiQueryRetriever."""
        # Cada línea de la respuesta se toma como una consulta: se pide una por línea.
        return ChatPromptTemplate.from_template(
            """Eres un asistente de helpdesk experto. Tu tarea es generar múltiples
versiones de la consulta del usuario para recuperar documentos relevantes de una
base de conocimiento de soporte técnico.

Genera 3 versiones diferentes de la consulta original, considerando:
- Sinónimos técnicos
- Diferentes formas de expresar el mismo problema
- Variaciones en terminología de helpdesk

Escribe cada versión en una línea distinta, sin numerarlas ni añadir texto adicional.

Consulta original: {question}

Versiones alternativas:"""
        )

    def buscar(self, consulta: str) -> Dict[str, Any]:
        """Busca respuestas usando MultiQueryRetriever."""
        # Todas las salidas incluyen "contexto": los fragmentos recuperados que evalúa el clasificador.
        if not self.retriever:
            return {
                "respuesta": "Sistema RAG no disponible. Verifique la configuración.",
                "confianza": 0.0,
                "fuentes": [],
                "contexto": ""
            }

        try:
            # Buscar documentos relevantes con MultiQueryRetriever
            try:
                documentos = self.retriever.invoke(consulta)
            except Exception:
                # La colección pudo recrearse ("Reconfigurar RAG" en otra sesión): se reabre y se reintenta una vez.
                self._load_vectorstore()
                if not self.retriever:
                    raise
                documentos = self.retriever.invoke(consulta)

            if not documentos:
                return {
                    "respuesta": "No encontré información relevante en la base de conocimiento.",
                    "confianza": 0.1,
                    "fuentes": [],
                    "contexto": ""
                }

            # Extraer información de los documentos
            contexto_partes = []
            fuentes = []

            for i, doc in enumerate(documentos[:3]):  # Usar top 3 documentos
                contenido = doc.page_content.strip()
                if contenido:
                    contexto_partes.append(f"Documento {i+1}: {contenido}")

                    # Extraer fuentes
                    filename = doc.metadata.get('filename', f'doc_{i+1}')
                    if filename not in fuentes:
                        fuentes.append(filename)

            if not contexto_partes:
                return {
                    "respuesta": "Documentos encontrados pero sin contenido útil.",
                    "confianza": 0.2,
                    "fuentes": fuentes,
                    "contexto": ""
                }

            # Generar respuesta usando el contexto encontrado
            contexto = "\n\n".join(contexto_partes)
            respuesta = self._generar_respuesta(consulta, contexto)

            # Calcular confianza basada en la relevancia
            confianza = self._calcular_confianza(consulta, documentos)

            return {
                "respuesta": respuesta,
                "confianza": confianza,
                "fuentes": fuentes,
                "contexto": contexto
            }

        except Exception as e:
            print(f"❌ Error en búsqueda RAG: {str(e)}")
            return {
                "respuesta": f"Error interno en la búsqueda: {str(e)}",
                "confianza": 0.0,
                "fuentes": [],
                "contexto": ""
            }

    def _generar_respuesta(self, consulta: str, contexto: str) -> str:
        """Genera una respuesta basada en el contexto encontrado."""
        prompt = ChatPromptTemplate.from_template(
            """Eres un asistente de helpdesk experto. Responde a la consulta del usuario
basándote únicamente en el contexto proporcionado de la base de conocimiento.

Instrucciones:
- Proporciona una respuesta clara, directa y útil
- Si el contexto no contiene información suficiente, dilo claramente
- Mantén un tono profesional pero amigable
- No inventes información que no esté en el contexto

Contexto de la base de conocimiento:
{contexto}

Consulta del usuario: {consulta}

Respuesta:"""
        )

        # Si el modelo falla se lanza el error: buscar() lo convierte en un resultado sin fuentes y el grafo escala.
        try:
            response = self.llm.invoke(prompt.format(consulta=consulta, contexto=contexto))
            return response.content.strip()
        except Exception as e:
            raise RuntimeError(f"Error generando respuesta: {str(e)}") from e

    def _calcular_confianza(self, consulta: str, documentos: List) -> float:
        """Calcula la confianza basada en la relevancia de los documentos."""
        if not documentos:
            return 0.0

        # Factores para calcular confianza
        num_docs = len(documentos)
        # Palabras de la consulta sin signos (¿?¡!,.), de más de 3 letras y que no sean PALABRAS_VACIAS.
        palabras_consulta = {p.strip(string.punctuation + "¿¡") for p in consulta.lower().split()}
        palabras_consulta = {p for p in palabras_consulta if len(p) > 3 and p not in PALABRAS_VACIAS}

        puntuacion_relevancia = 0
        total_contenido = 0
        evaluados = documentos[:3]

        for doc in evaluados:  # Evaluar top 3
            palabras_doc = re.findall(r"\w+", doc.page_content.lower())
            total_contenido += len(palabras_doc)

            # Contar coincidencias de palabras clave
            # Coincide si alguna palabra del documento empieza por la raíz (la palabra sin sus 3 últimas letras,
            # mínimo 5): cancelo ~ cancelar, pero contraseña (raíz "contras") no coincide con contrato.
            coincidencias = sum(1 for palabra in palabras_consulta
                              if any(p.startswith(palabra[:max(5, len(palabra) - 3)]) for p in palabras_doc))

            puntuacion_relevancia += coincidencias

        # Normalizar puntuación
        if palabras_consulta and total_contenido > 0:
            # Media por documento evaluado: proporción de palabras de la consulta que aparecen (0 a 1).
            confianza_base = puntuacion_relevancia / (len(palabras_consulta) * len(evaluados))

            # Bonus por tener múltiples documentos relevantes
            bonus_documentos = min(num_docs / 4.0, 0.2)

            # Bonus por longitud adecuada del contenido
            bonus_contenido = min(total_contenido / 1000.0, 0.1)

            # Los bonus se escalan con la base: sin coincidencias no suman (antes añadían unos 0.3 fijos).
            confianza_final = min(confianza_base * (1 + bonus_documentos + bonus_contenido), 1.0)

            return round(confianza_final, 2)

        return 0.3  # Confianza mínima si se encontraron documentos
