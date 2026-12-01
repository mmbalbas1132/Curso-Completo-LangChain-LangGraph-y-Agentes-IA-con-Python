# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Versión comentada de graph.py (proyecto helpdesk_system, Tema 4).
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (graph.py) va marcado con "MEJORA n" y se resume en las
# SUGERENCIAS del final. El original no se modifica.
#
# Este módulo define el GRAFO de LangGraph del helpdesk: busca en la
# base de conocimiento (RAG), clasifica la consulta y la responde
# automáticamente o la ESCALA a un agente humano (human-in-the-loop).
# El estado de cada ticket se guarda en SQLite con un CHECKPOINTER.
# No es ejecutable: lo usa la app (1.5).
#
# - TypedDict, Optional, List, Annotated: tipos del estado. Optional[X]
#   significa "X o None". MEJORA 2: se quitan Dict y Any, que el
#   original importaba sin usar.
# - string: signos de puntuación (MEJORA 6).
# - add (operator): reducer que CONCATENA listas (ver 4.3).
# - ChatDeepSeek: MEJORA 1, modelo de chat de DeepSeek en lugar de
#   ChatOpenAI (cuya línea queda comentada).
# - VectorRAGSystem: el motor RAG (1.3).
# - ChatPromptTemplate: plantilla de prompt.
# - StateGraph, START, END: constructor del grafo y nodos virtuales.
# - sqlite3: base de datos SQLite de la biblioteca estándar.
# - SqliteSaver: checkpointer que guarda una instantánea del estado en
#   SQLite tras cada paso, organizada por hilos (thread_id). Está en el
#   paquete langgraph-checkpoint-sqlite, que se instala aparte (no
#   estaba instalado; se ha añadido a requirements.txt).
# ============================================================
from typing import TypedDict, Optional, List, Annotated
import string
from operator import add
# from langchain_openai import ChatOpenAI
# Modelo de chat de DeepSeek en lugar de OpenAI (necesita DEEPSEEK_API_KEY en el .env).
from langchain_deepseek import ChatDeepSeek
# Registra config y rag_system -> versiones _limpio (ver modulos_limpios.py).
# MEJORA 2: "config" y "rag_system" son las versiones _limpio (ver
# modulos_limpios.py) y se importan solo las constantes usadas.
import modulos_limpios
from rag_system import VectorRAGSystem
from config import CHROMADB_PATH, HELPDESK_DB_PATH, UMBRAL_CONFIANZA
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
import sqlite3
# Paquete aparte: langgraph-checkpoint-sqlite.
from langgraph.checkpoint.sqlite import SqliteSaver

# MEJORA 11: el original abría una conexión SQLite nueva en cada
# compilar(), es decir, en cada sesión de la app y en cada
# "Reconfigurar RAG", y nunca las cerraba. Con varias conexiones y
# varios checkpointers, cada uno con su propio bloqueo, dos sesiones
# podían escribir a la vez. Ahora se crea UN SqliteSaver la primera vez
# y se reutiliza (SqliteSaver protege sus escrituras con un
# threading.Lock, comprobado en el código instalado).
# global _checkpointer: permite modificar la variable del módulo desde
# dentro de la función.
# Un único checkpointer por proceso: todas las sesiones de la app comparten conexión y bloqueo.
_checkpointer = None

def obtener_checkpointer():
    """Crea el checkpointer SQLite la primera vez y después devuelve siempre el mismo."""
    global _checkpointer
    if _checkpointer is None:
        # Ruta de config (desde RAIZ): la base no depende del directorio desde el que se lanza la app.
        conn = sqlite3.connect(HELPDESK_DB_PATH, check_same_thread=False)
        _checkpointer = SqliteSaver(conn)
    return _checkpointer

# ============================================================
# BLOQUE 1 — ESTADO DEL TICKET
# ------------------------------------------------------------
# Claves que viajan por el grafo:
# - consulta: texto del usuario.
# - categoria: decisión del clasificador.
# - respuesta_rag, confianza, fuentes, contexto_rag: resultado del RAG.
# - requiere_humano: True si se escala.
# - respuesta_humano: lo que escribe el agente en la app.
# - respuesta_final: lo que verá el usuario.
# - historial: Annotated[List[str], add] -> los mensajes de cada nodo se
#   ACUMULAN (reducer add); el resto de claves se sustituyen.
# Ojo: el comentario original de categoria dice "automatica" o
# "escalada", pero el código usa "automatico" y "escalado".
# ============================================================
# Definicion del Estado
class HelpdeskState(TypedDict):
    consulta: str
    # Valores que usa el código: "automatico" o "escalado".
    categoria: str # "automatica" o "escalada"
    respuesta_rag: Optional[str]
    confianza: float
    fuentes: List[str]
    contexto_rag: Optional[str]
    requiere_humano: bool
    respuesta_humano: Optional[str]
    respuesta_final: Optional[str]
    # Reducer add: los mensajes de cada nodo se acumulan.
    historial: Annotated[List[str], add]

# ============================================================
# BLOQUE 2 — CONSTRUCTOR
# ------------------------------------------------------------
# MEJORA 1: ChatDeepSeek(model="deepseek-chat", temperature=0.1) en
# lugar de ChatOpenAI. Este modelo solo se usa para clasificar.
# VectorRAGSystem crea su propio modelo (1.3).
# ============================================================
class HelpdeskGraph:
    """Grafo del sistema Helpdesk."""

    def __init__(self):
        # self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1)
        self.rag = VectorRAGSystem(chroma_path=CHROMADB_PATH)
        self.graph = None

# ============================================================
# BLOQUE 3 — NODO rag
# ------------------------------------------------------------
# Llama a rag.buscar() y devuelve una actualización parcial del estado.
# MEJORA 3: contexto_rag recibe los fragmentos recuperados
# (resultado["contexto"]); en el original recibía la respuesta
# generada, la misma que respuesta_rag.
# MEJORA 4: el original escribía f"Confianza: {resultado["confianza"]}"
# (comillas dobles dentro de comillas dobles), que solo es válido desde
# Python 3.12, y un f-string sin variables. Ahora se usan comillas
# simples dentro y sin f donde no hay variables.
# MEJORA 10 (en todos los nodos): anotaciones state: HelpdeskState y
# -> dict, y erratas corregidas en las docstrings.
# ============================================================
    def procesar_rag(self, state: HelpdeskState) -> dict:
        """Busca el contexto de la consulta utilizando el sistema RAG."""
        consulta = state['consulta']
        resultado = self.rag.buscar(consulta)
        return {
            "respuesta_rag": resultado["respuesta"],
            "confianza": resultado["confianza"],
            "fuentes": resultado["fuentes"],
            # Fragmentos recuperados (no la respuesta generada): es lo que evalúa el clasificador.
            "contexto_rag": resultado["contexto"],
            "historial": [
                "RAG ejecutado con MultiQueryRetriever",
                f"Confianza: {resultado['confianza']}",
                f"Fuentes consultadas: {len(resultado['fuentes'])}"
            ]
        }

# ============================================================
# BLOQUE 4 — NODO clasificar
# ------------------------------------------------------------
# Decide si la consulta se responde sola ("automatico") o se escala.
#
# MEJORA 5: si el RAG no devolvió fuentes (no encontró nada o falló),
# se escala directamente, sin llamar al modelo. En el original el
# modelo podía clasificar como automático un texto como "Error interno
# en la búsqueda..." y el usuario lo recibía como respuesta.
#
# MEJORA 6: el original buscaba "automatico" EN CUALQUIER PARTE de la
# respuesta y antes que "escalado": "escalado: no es automático..."
# se clasificaba como automático (comprobado). Ahora:
#   1) decide la PRIMERA palabra (sin signos: "**Escalado**." vale);
#   2) si no decide y la respuesta menciona "escalado", se escala
#      (opción prudente);
#   3) si no, se usa la confianza.
# El prompt pide además empezar por "automatico" o "escalado".
# MEJORA 7: el umbral sale de config (UMBRAL_CONFIANZA) y se compara
# con ">", como dice el prompt (">0.6"); el original usaba ">= 0.60".
# MEJORA 8: si la llamada al modelo falla, el historial incluye el
# error (el original lo descartaba).
# ============================================================
    def clasificar_con_contexto(self, state: HelpdeskState) -> dict:
        """Clasifica la consulta para responder automaticamente o escalar con el contexto del RAG."""
        consulta = state['consulta']
        contexto_rag = state.get('contexto_rag', '')
        confianza = state.get('confianza', 0)

        # Sin fuentes (no se encontró nada o falló la búsqueda) no hay respuesta que dar: se escala sin preguntar al modelo.
        if not state.get('fuentes'):
            return {
                "categoria": "escalado",
                "historial": ["Clasificación con contexto: escalado (la búsqueda no devolvió fuentes)"]
            }

        prompt = ChatPromptTemplate.from_template(
            """Analiza esta consulta de helpdesk y decide si puede responderse automáticamente o necesita escalado:

CONSULTA DEL USUARIO: {consulta}

INFORMACIÓN ENCONTRADA EN LA BASE DE CONOCIMIENTO:
{contexto_rag}

CONFIANZA DE LA BÚSQUEDA: {confianza}

Criterios de decisión:
- AUTOMATICO: Si la información de la BD responde completamente la consulta,
  tiene buena confianza (>0.6), y es un tema estándar/procedimiento conocido

- ESCALADO: Si la información es insuficiente, confianza baja, problema complejo/único,
  requiere acceso a sistemas internos, o involucra decisiones de negocio

Empieza tu respuesta con la palabra "automatico" o "escalado", seguida de una breve justificación (máximo 20 palabras):"""
        )

        try:
            response = self.llm.invoke(prompt.format(
                consulta=consulta,
                contexto_rag=contexto_rag,
                confianza=confianza
            ))

            content = response.content.strip().lower()
            # Decide la PRIMERA palabra: "escalado: no es automático" no debe leerse como automático.
            palabras = content.split()
            primera = palabras[0].strip(string.punctuation) if palabras else ""

            if primera in ("automatico", "automático"):
                categoria = "automatico"
            elif primera == "escalado":
                categoria = "escalado"
            # Si la primera palabra no decide, la opción prudente: escalar si se menciona el escalado.
            elif "escalado" in content:
                categoria = "escalado"
            else:
                categoria = "automatico" if confianza > UMBRAL_CONFIANZA else "escalado"

            return {
                "categoria": categoria,
                "historial": [
                    f"Clasificación con contexto: {categoria}",
                    f"Justificación: {response.content}"
                ]
            }
        except Exception as e:
            categoria = "automatico" if confianza > UMBRAL_CONFIANZA else "escalado"
            return {
                "categoria": categoria,
                "historial": [f"Error en la clasificación ({e}), usando confianza: {confianza}"]
            }

# ============================================================
# BLOQUE 5 — NODOS escalado, procesar_humano y respuesta_final
# ------------------------------------------------------------
# - preparar_escalado: marca requiere_humano=True.
# - procesar_respuesta_humano: copia respuesta_humano en
#   respuesta_final.
# - generar_respuesta_final: usa la respuesta del RAG y añade las
#   fuentes; si ya hay respuesta_final (la del humano), no la toca.
# ============================================================
    def preparar_escalado(self, state: HelpdeskState) -> dict:
        """Prepara el escalado a un humano."""
        return {
            "requiere_humano": True,
            "historial": ["Escalado a agente humano - esperando intervención."]
        }

    def procesar_respuesta_humano(self, state: HelpdeskState) -> dict:
        """Procesa la respuesta del humano."""
        respuesta_humano = state.get("respuesta_humano", "")

        if respuesta_humano:
            return {
                "respuesta_final": respuesta_humano,
                "historial": ["Agente humano proporcionó respuesta."]
            }

        return {
            "historial": ["Esperando respuesta del agente humano"]
        }

    def generar_respuesta_final(self, state: HelpdeskState) -> dict:
        """Genera la respuesta final del sistema al ticket del usuario."""
        if state.get("respuesta_final"):
            return {
                "historial": ["Respuesta final proporcionada por agente humano."]
            }

        # Si no hay respueta final, la generamos con IA (usamos la respueta del sistema RAG)
        respuesta_rag = state.get("respuesta_rag", "")
        fuentes = state.get("fuentes", [])

        # Enriquecer respuesta final
        respuesta_final = respuesta_rag
        if fuentes:
            fuentes_texto = ", ".join(fuentes)
            respuesta_final += f"\n\nFuentes consultadas: {fuentes_texto}"

        return {
            "respuesta_final": respuesta_final,
            "historial": ["Respuesta final generada automaticamente."]
        }

# ============================================================
# BLOQUE 6 — FUNCIONES DE ROUTING
# ------------------------------------------------------------
# Reciben el estado y devuelven el NOMBRE de una rama; el diccionario
# (path_map) de add_conditional_edges traduce ese nombre a un nodo:
# - decidir_desde_clasificacion: "respuesta_final" o "escalado".
# - decidir_desde_humano: "procesar_humano" si ya hay respuesta del
#   agente; si no, "esperar", que lleva a END.
# ============================================================
    # Funciones de enrutamiento
    def decidir_desde_clasificacion(self, state: HelpdeskState) -> str:
        """Decide hacia donde ir despues de la clasificacion con contexto RAG."""
        categoria = state.get("categoria", "escalado")
        if categoria == "automatico":
            return "respuesta_final"
        else:
            return "escalado"

    def decidir_desde_humano(self, state: HelpdeskState) -> str:
        """Decide si continuar o esperar respuesta humana."""
        respuesta_humano = state.get("respuesta_humano", "")

        if respuesta_humano:
            return "procesar_humano"
        else:
            return "esperar"

# ============================================================
# BLOQUE 7 — CONSTRUIR EL GRAFO
# ------------------------------------------------------------
#   START -> rag -> clasificar --automatico--> respuesta_final -> END
#                             \--escalado--> escalado --esperar--> END
#                                                 \--procesar_humano--> procesar_humano -> END
#
# Cómo continúa un ticket escalado (comprobado con modelo simulado):
# 1) La primera ejecución termina en END tras "escalado".
# 2) La app llama a update_state(config, {"respuesta_humano": ...}):
#    crea un checkpoint nuevo con ese valor, como si lo hubiera escrito
#    el último nodo ejecutado ("escalado"). Con la respuesta ya puesta,
#    decidir_desde_humano elige "procesar_humano" como siguiente nodo.
# 3) stream(None, config) reanuda desde ese checkpoint y ejecuta
#    procesar_humano.
# ============================================================
    def crear_grafo(self):
        """Crear el grafo de LangGraph con los nodos y control de flujo."""
        graph = StateGraph(HelpdeskState)

        # Agregar nodos
        graph.add_node("rag", self.procesar_rag)
        graph.add_node("clasificar", self.clasificar_con_contexto)
        graph.add_node("escalado", self.preparar_escalado)
        graph.add_node("respuesta_final", self.generar_respuesta_final)
        graph.add_node("procesar_humano", self.procesar_respuesta_humano)

        # Definir la estructura del grafo
        graph.add_edge(START, "rag")
        graph.add_edge("rag", "clasificar")

        # Edges condicionales del grafo
        graph.add_conditional_edges(
            "clasificar",
            self.decidir_desde_clasificacion,
            {
                "respuesta_final": "respuesta_final",
                "escalado": "escalado"
            }
        )

        graph.add_conditional_edges(
            "escalado",
            self.decidir_desde_humano,
            {
                "procesar_humano": "procesar_humano",
                "esperar": END # Pausar la ejecucion del grafo hasta que responda el humano
            }
        )

        graph.add_edge("procesar_humano", END)
        graph.add_edge("respuesta_final", END)

        self.graph = graph

        return graph

# ============================================================
# BLOQUE 8 — COMPILAR CON CHECKPOINTER
# ------------------------------------------------------------
# - sqlite3.connect(..., check_same_thread=False): Streamlit puede usar
#   la conexión desde otro hilo; así lo muestra también la
#   documentación oficial de LangGraph.
# - SqliteSaver(conn): checkpointer. Con él hay que pasar siempre
#   config={"configurable": {"thread_id": ...}}; la app usa el id del
#   ticket.
# - interrupt_before=["procesar_humano"]: punto de parada estático antes
#   de ese nodo. Ojo: en este grafo no llega a actuar (comprobado): la
#   primera ejecución ya termina en END, y al reanudar con None la
#   ejecución continúa. La documentación oficial no recomienda las
#   interrupciones estáticas para human-in-the-loop (ver SUGERENCIAS).
# MEJORA 9: la base es HELPDESK_DB_PATH (con RAIZ); el original usaba
# "helpdesk.db" relativo a la carpeta desde la que se lanza la app.
# MEJORA 11: el checkpointer se obtiene con obtener_checkpointer(), el
# mismo para todo el proceso.
# ============================================================
    def compilar(self):
        """Compila el grafo con checkpointer."""
        if not self.graph:
            self.crear_grafo()

        checkpointer = obtener_checkpointer()

        compiled = self.graph.compile(
            checkpointer=checkpointer,
            interrupt_before=["procesar_humano"]
        )

        return compiled

# Atajo que usa la app: crea el HelpdeskGraph y lo devuelve compilado.
def crear_helpdesk():
    helpdesk = HelpdeskGraph()
    return helpdesk.compilar()


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Usar DeepSeek como modelo de chat. APLICADO (MEJORA 1).
#
# 2) Imports explícitos y sin nombres sin usar. APLICADO (MEJORA 2).
#
# 3) contexto_rag con los fragmentos recuperados. APLICADO (MEJORA 3).
#
# 4) f-strings compatibles y sin f innecesaria. APLICADO (MEJORA 4).
#
# 5) Escalar sin consultar al modelo si no hay fuentes.
#    APLICADO (MEJORA 5).
#
# 6) Interpretar la clasificación por la primera palabra, con regla
#    prudente. APLICADO (MEJORA 6).
#
# 7) Umbral coherente con el prompt. APLICADO (MEJORA 7).
#
# 8) Registrar el error de clasificación. APLICADO (MEJORA 8).
#
# 9) Ruta de la base de tickets desde config. APLICADO (MEJORA 9).
#
# 10) Anotaciones de tipos y erratas de las docstrings.
#     APLICADO (MEJORA 10).
#
# 11) Sustituir interrupt_before y la salida a END por la función
#     interrupt() dentro de un nodo, que es lo que recomienda la
#     documentación para human-in-the-loop. Cambiaría la estructura del
#     grafo y de la app. No lo aplico.
#
# 12) Pedir la clasificación con salida estructurada
#     (with_structured_output) en lugar de analizar texto. No lo aplico.
#
# 13) Un único checkpointer (y conexión) por proceso.
#     APLICADO (MEJORA 11).
#
# Incoherencias comentarios/código: el comentario de categoria
# ("automatica"/"escalada") no coincide con los valores del código
# ("automatico"/"escalado"); se conserva y se aclara debajo.
