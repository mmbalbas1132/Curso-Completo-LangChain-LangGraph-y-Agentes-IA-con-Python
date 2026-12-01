from typing import TypedDict, Optional, List, Annotated
import string
from operator import add
# from langchain_openai import ChatOpenAI
# Modelo de chat de DeepSeek en lugar de OpenAI (necesita DEEPSEEK_API_KEY en el .env).
from langchain_deepseek import ChatDeepSeek
# Registra config y rag_system -> versiones _limpio (ver modulos_limpios.py).
import modulos_limpios
from rag_system import VectorRAGSystem
from config import CHROMADB_PATH, HELPDESK_DB_PATH, UMBRAL_CONFIANZA
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
import sqlite3
# Paquete aparte: langgraph-checkpoint-sqlite.
from langgraph.checkpoint.sqlite import SqliteSaver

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

class HelpdeskGraph:
    """Grafo del sistema Helpdesk."""

    def __init__(self):
        # self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1)
        self.rag = VectorRAGSystem(chroma_path=CHROMADB_PATH)
        self.graph = None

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

def crear_helpdesk():
    helpdesk = HelpdeskGraph()
    return helpdesk.compilar()
