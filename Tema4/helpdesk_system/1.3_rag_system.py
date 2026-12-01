# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Versión comentada de rag_system.py (proyecto helpdesk_system, Tema 4).
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (rag_system.py) va marcado con "MEJORA n" y se resume en las
# SUGERENCIAS del final. El original no se modifica.
#
# Este módulo es el motor RAG (Retrieval-Augmented Generation:
# generación aumentada con recuperación): busca en chroma_db los
# fragmentos relacionados con la consulta, pide al modelo de chat una
# respuesta basada SOLO en ellos y calcula una confianza. Lo usa el
# grafo (1.4). No es ejecutable: no lleva load_dotenv() (el .env lo
# carga setup_rag al importarse desde la app).
#
# - Chroma, OpenAIEmbeddings: base vectorial y embeddings (como en 1.2).
# - MultiQueryRetriever: usa un modelo para escribir varias versiones de
#   la consulta, recupera documentos con cada una y devuelve la unión
#   sin repetidos.
#   MEJORA 1: en LangChain 1.x está en langchain_classic; "from
#   langchain.retrievers.multi_query import ..." del original da
#   ModuleNotFoundError con las versiones instaladas (comprobado).
# - logging: registro de mensajes de las bibliotecas.
# - re, string: expresiones regulares y signos de puntuación, para
#   calcular la confianza (MEJORA 7).
# - ChatDeepSeek: MEJORA 2, modelo de chat de DeepSeek en lugar de
#   ChatOpenAI (cuya línea queda comentada).
# - ChatPromptTemplate: plantilla de prompt con huecos {variable}.
# ============================================================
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
# MEJORA 3: "config" es 1.1_config_limpio.py (ver modulos_limpios.py) y
# se importan solo las constantes usadas, no "from config import *".
import modulos_limpios
from config import CHROMADB_PATH, EMBEDDINGS_MODEL

# MEJORA 7: lista de palabras comunes que no se cuentan al calcular la
# confianza (ver BLOQUE 6). Es un conjunto (set): buscar en él es rápido.
# Palabras frecuentes que no indican el tema de la consulta: no cuentan para la confianza.
PALABRAS_VACIAS = {
    "tengo", "tiene", "puedo", "puede", "para", "como", "cómo", "esta", "este", "esto", "está",
    "estoy", "quiero", "necesito", "hacer", "sobre", "cuando", "donde", "dónde", "porque", "pero",
    "desde", "hasta", "entre", "todo", "toda", "algo", "nada", "mucho", "también", "ayuda"
}

# ============================================================
# BLOQUE 1 — CONSTRUCTOR
# ------------------------------------------------------------
# MEJORA 3: la ruta por defecto era "chroma_db", relativa a la carpeta
# desde la que se lanza el programa; ahora es CHROMADB_PATH (con RAIZ).
#
# Se crean los embeddings (OpenAI) y el modelo de chat:
# - MEJORA 2: ChatDeepSeek(model="deepseek-chat", temperature=0).
#   temperature=0 pide respuestas lo más deterministas posible.
#   Necesita DEEPSEEK_API_KEY; los embeddings, OPENAI_API_KEY.
#
# MEJORA 4: el original activaba el logger
# "langchain.retrievers.multi_query", que ya no existe en LangChain 1.x:
# la línea no tenía efecto. El módulo instalado crea su logger con
# logging.getLogger(__name__), es decir,
# "langchain_classic.retrievers.multi_query" (comprobado leyendo el
# código instalado). Con nivel INFO muestra las consultas generadas.
# ============================================================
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

# ============================================================
# BLOQUE 2 — CARGAR LA BASE Y CREAR EL RETRIEVER
# ------------------------------------------------------------
# Si chroma_db no existe, avisa y deja retriever en None (buscar() lo
# detecta). Si existe:
# - as_retriever(search_type="similarity", search_kwargs={"k": 4}):
#   convierte la base en un retriever que devuelve los 4 fragmentos más
#   parecidos a cada consulta.
# - MultiQueryRetriever.from_llm(retriever, llm, prompt): envuelve ese
#   retriever; el modelo genera variantes de la consulta y se juntan los
#   resultados de todas, sin repetidos.
# Ojo: cualquier error se captura y solo se imprime; el sistema queda
# "no disponible" en lugar de romper la app.
# ============================================================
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

# ============================================================
# BLOQUE 3 — PROMPT DE MULTI-QUERY
# ------------------------------------------------------------
# El analizador de MultiQueryRetriever toma CADA LÍNEA de la respuesta
# del modelo como una consulta y descarta las vacías (comprobado
# leyendo LineListOutputParser en el código instalado).
# MEJORA 5: el original no lo decía en el prompt; si el modelo añadía
# una frase de introducción o numeraba las versiones, esa línea también
# se usaba como consulta. Ahora se pide una versión por línea, sin
# numerar ni añadir texto.
# ============================================================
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

# ============================================================
# BLOQUE 4 — BUSCAR Y RESPONDER
# ------------------------------------------------------------
# Devuelve siempre un diccionario con respuesta, confianza, fuentes y
# (MEJORA 6) contexto:
# 1) retriever.invoke(consulta): documentos recuperados.
# 2) Con los 3 primeros arma el CONTEXTO ("Documento 1: ...") y la
#    lista de FUENTES (filename, sin repetir).
# 3) _generar_respuesta: el modelo responde a partir del contexto.
# 4) _calcular_confianza: puntuación de 0 a 1.
# Si falla algo, la respuesta es un texto de error y fuentes = []; el
# grafo escala esos casos (1.4, MEJORA 5 de graph).
#
# MEJORA 8: si la búsqueda falla, se reabre la colección y se reintenta
# UNA vez. Si "Reconfigurar RAG" (o 1.2) recrea la colección desde otra
# sesión, esta instancia apuntaba a la colección borrada y todas sus
# búsquedas fallaban. Comprobado: tras reconstruir con otra instancia,
# la búsqueda vuelve a funcionar.
#
# MEJORA 6: el original no devolvía el contexto, y el grafo guardaba
# como "contexto_rag" la RESPUESTA generada. Ahora "contexto" son los
# fragmentos recuperados, que es lo que debe evaluar el clasificador.
# ============================================================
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

# ============================================================
# BLOQUE 5 — GENERAR LA RESPUESTA
# ------------------------------------------------------------
# prompt.format(...) rellena la plantilla y devuelve el texto completo;
# llm.invoke(texto) devuelve un mensaje cuyo texto está en .content.
# El prompt pide responder SOLO con el contexto y decir si no basta.
#
# MEJORA 9: el original, si el modelo fallaba, DEVOLVÍA el texto
# "Error generando respuesta: ..." como si fuera una respuesta; con
# fuentes y confianza normales, el grafo podía entregarlo al usuario.
# Ahora lanza el error (raise ... from e conserva el error original):
# buscar() lo captura y devuelve un resultado sin fuentes, y el grafo
# escala el ticket (comprobado).
# ============================================================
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

# ============================================================
# BLOQUE 6 — CALCULAR LA CONFIANZA (heurística del curso)
# ------------------------------------------------------------
# La confianza es una heurística propia del proyecto (no es una
# función de LangChain): mide cuántas palabras de la consulta aparecen
# en los documentos recuperados, más dos pequeños bonus.
#
# MEJORA 7: la fórmula original inflaba y desinflaba la confianza
# (comprobado con documentos de prueba):
# - buscaba SUBCADENAS ("del" está dentro de casi cualquier texto) y
#   SUMABA las coincidencias de los 3 documentos: "el gato del vecino"
#   contra documentos sin relación daba 0.97;
# - no quitaba signos: "¿Cómo cancelo mi suscripción?" contra un
#   documento sobre cancelar la suscripción daba 0.22.
# Ahora:
# - se quitan los signos, las palabras de 3 letras o menos y las
#   PALABRAS_VACIAS (tengo, puedo, para, como...);
# - una palabra coincide si alguna palabra del documento empieza por
#   su raíz: la palabra sin sus 3 últimas letras, con un mínimo de 5
#   (cancelo ~ cancelar; contraseña -> "contras", que no coincide
#   con contrato);
# - la base es la MEDIA por documento (de 0 a 1);
# - los bonus se MULTIPLICAN por la base: sin coincidencias no suman
#   (antes añadían unos 0.3 fijos a cualquier resultado).
# Resultados con los mismos documentos de prueba: 0.0 y 1.0.
# Ojo: sigue siendo una aproximación por palabras. "Tengo que cambiar
# la dirección de mi contrato" contra un texto sobre cambiar la
# contraseña da 0.81 (coinciden "cambiar" y la raíz "contr"). La
# decisión principal la toma el clasificador (1.4); ver SUGERENCIAS.
# ============================================================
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


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Imports compatibles con LangChain 1.x (langchain_classic) y Chroma
#    desde langchain_chroma. APLICADO (MEJORA 1).
#
# 2) Usar DeepSeek como modelo de chat. APLICADO (MEJORA 2).
#
# 3) Importar solo las constantes usadas y ruta por defecto desde config.
#    APLICADO (MEJORA 3).
#
# 4) Corregir el nombre del logger de MultiQueryRetriever.
#    APLICADO (MEJORA 4).
#
# 5) Pedir una consulta por línea en el prompt de multi-query.
#    APLICADO (MEJORA 5).
#
# 6) Devolver el contexto recuperado. APLICADO (MEJORA 6).
#
# 7) Corregir la fórmula de confianza. APLICADO (MEJORA 7).
#
# 8) Reabrir la colección si se recreó desde otra sesión.
#    APLICADO (MEJORA 8).
#
# 9) No devolver el error de generación como respuesta.
#    APLICADO (MEJORA 9).
#
# 10) Usar la puntuación de similitud de Chroma
#    (similarity_search_with_score) en lugar de contar palabras. Cambiaría
#    el diseño del retriever. No lo aplico.
#
# 11) logging.basicConfig() en el constructor configura el registro de
#    todo el programa; sería mejor hacerlo en el punto de entrada.
#    No lo aplico.
#
# Incoherencias comentarios/código: no se han detectado.
