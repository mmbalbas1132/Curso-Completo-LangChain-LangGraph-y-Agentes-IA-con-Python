# 1.4 Grafo del helpdesk: RAG, clasificación y escalado humano (`graph.py`)

> **Cómo usar este texto.** Léelo en orden: *Antes de empezar*, *Tutorial* y, cuando lo necesites, *Guía práctica*, *Referencia* y *Explicación*. Al final hay una *Autoevaluación* con respuestas.
>
> **Procede de:** `Tema4/helpdesk_system/graph.py` (original, sin numerar; orden de estudio asignado: 1.4). Versiones generadas: `Tema4/helpdesk_system/1.4_graph.py` (comentada) y `Tema4/helpdesk_system/1.4_graph_limpio.py` (limpia). El original no se ha modificado.
>
> **Versión mejorada.** A petición del usuario (revisión de código y uso de DeepSeek), las versiones generadas incorporan 11 mejoras (`MEJORA 1` a `MEJORA 11`). Ver *Explicación → Cambios respecto al original*. Este módulo no es ejecutable y no lleva `load_dotenv()`.
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del archivo y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con las versiones indicadas en el documento 1.1 (langgraph 1.2.24, langgraph-checkpoint-sqlite 3.1.3, Python 3.14.4, entre otras).
>
> **Sobre las ejecuciones.** El grafo se ha ejecutado completo con un **modelo de chat simulado** y **embeddings simulados**, con la base de tickets en una carpeta temporal. Se han probado el flujo automático, el escalado con respuesta humana y la interpretación de la clasificación. No se ha llamado a DeepSeek.

---

## Antes de empezar

### Qué vas a aprender

- Cómo se combina un RAG con un grafo de LangGraph que decide si responder o escalar.
- Qué es un **checkpointer** y cómo guarda el estado de cada ticket (`thread_id`).
- Cómo se continúa un ticket escalado con `update_state` y `stream(None, ...)` (*human-in-the-loop*).
- Cómo interpretar de forma robusta la respuesta de un modelo clasificador.

### Qué necesitas

- `langgraph` y `langgraph-checkpoint-sqlite`. Este último no estaba instalado; se ha instalado y añadido a `requirements.txt`.
- `DEEPSEEK_API_KEY` y `OPENAI_API_KEY` en el `.env`.
- Los documentos 1.1 a 1.3, y del Tema 4: estado, reducers (4.3) y aristas condicionales (4.4).

### Mapa del tema

```text
Tema4/helpdesk_system/
├── 1.1 config        → constantes y rutas
├── 1.2 setup_rag     → crea chroma_db
├── 1.3 rag_system    → motor RAG
├── 1.4 graph         → grafo LangGraph                         ← ESTE DOCUMENTO
└── 1.5 app           → aplicación Streamlit (usa crear_helpdesk)
```

### Glosario

| Término | Definición |
|---|---|
| **Estado** | Diccionario que recorre el grafo; aquí, `HelpdeskState`. |
| **Reducer `add`** | Hace que una clave lista **acumule** lo que devuelven los nodos (ver 4.3). |
| **Arista condicional** | Transición cuyo destino elige una función de routing (ver 4.4). |
| **`path_map`** | Diccionario que traduce lo que devuelve la función de routing a nombres de nodo. |
| **Checkpointer** | Guarda una instantánea del estado tras cada paso, organizada por hilos. |
| **Hilo (`thread_id`)** | Identificador de una conversación o ticket; cada uno tiene su propio estado guardado. |
| **`SqliteSaver`** | Checkpointer que guarda en un archivo SQLite. |
| **`get_state(config)`** | Devuelve la instantánea más reciente del hilo: `.values` (estado) y `.next` (nodos pendientes; `()` si terminó). |
| **`update_state(config, valores)`** | Crea un checkpoint nuevo con valores cambiados. |
| **Human-in-the-loop** | Flujo en el que una persona interviene antes de continuar. |
| **Interrupción estática** | `interrupt_before` / `interrupt_after` al compilar: pausa antes o después de ciertos nodos. |

---

## Tutorial

### Preparación

Este módulo no se ejecuta solo: la app (1.5) llama a `crear_helpdesk()`.

---

### Lección 1 — Imports (MEJORAS 1 y 2)

```python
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
```

- **MEJORA 1.** `ChatDeepSeek` en lugar de `ChatOpenAI`.
- **MEJORA 2.** Imports explícitos de `config`; se quitan `Dict` y `Any`, que no se usaban.
- `SqliteSaver` está en el paquete `langgraph-checkpoint-sqlite`, que la documentación indica que *«Needs to be installed separately»*. En este entorno no estaba instalado: `ModuleNotFoundError: No module named 'langgraph.checkpoint.sqlite'` ✅. Se ha instalado (3.1.3) y añadido a `requirements.txt`.

---

### Lección 2 — El estado del ticket

```python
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
```

| Clave | Quién la escribe |
|---|---|
| `consulta` | La app (estado inicial) |
| `respuesta_rag`, `confianza`, `fuentes`, `contexto_rag` | Nodo `rag` |
| `categoria` | Nodo `clasificar` |
| `requiere_humano` | Nodo `escalado` |
| `respuesta_humano` | La app, con `update_state` |
| `respuesta_final` | Nodos `respuesta_final` o `procesar_humano` |
| `historial` | Todos (se acumula con `add`) |

- 🔀 El comentario original de `categoria` dice `"automatica"` o `"escalada"`, pero el código usa `"automatico"` y `"escalado"`. Se conserva y se aclara encima.
- `Optional[str]` significa «texto o `None`».

---

### Lección 3 — Constructor y nodo `rag` (MEJORAS 1, 3 y 4)

```python
    def __init__(self):
        # self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1)
        self.rag = VectorRAGSystem(chroma_path=CHROMADB_PATH)
        self.graph = None
```

```python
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
```

- `self.llm` solo se usa para **clasificar**; el RAG tiene su propio modelo (1.3).
- **MEJORA 3.** El original guardaba en `contexto_rag` la **respuesta** generada (`resultado["respuesta"]`), igual que `respuesta_rag`. Ahora guarda los fragmentos recuperados.
- **MEJORA 4.** El original escribía `f"Confianza: {resultado["confianza"]}"`, con comillas dobles dentro de comillas dobles. Funciona con Python 3.14 ✅, pero solo es válido desde Python 3.12. Además había un f-string sin variables.

---

### Lección 4 — Nodo `clasificar` (MEJORAS 5 a 8)

**MEJORA 5. Sin fuentes, se escala sin preguntar al modelo.**

```python
        # Sin fuentes (no se encontró nada o falló la búsqueda) no hay respuesta que dar: se escala sin preguntar al modelo.
        if not state.get('fuentes'):
            return {
                "categoria": "escalado",
                "historial": ["Clasificación con contexto: escalado (la búsqueda no devolvió fuentes)"]
            }
```

En el original, si la búsqueda fallaba, el modelo podía clasificar como «automático» un texto como «Error interno en la búsqueda…», y el usuario lo recibía como respuesta. Con la mejora, en ese caso se hacen **0 llamadas** al modelo ✅.

**MEJORA 6. Interpretar la respuesta por la primera palabra.**

```python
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
```

🔀 El original buscaba `"automatico"` en cualquier parte de la respuesta, y antes que `"escalado"`. Comprobado ✅:

| Respuesta del modelo | Original | Mejorada (confianza 0.3 / 0.9) |
|---|---|---|
| `escalado: no es automático, requiere revisión` | **automatico** | escalado / escalado |
| `No es automatico; escalado` | **automatico** | escalado / escalado |
| `**Escalado**. Requiere acceso` | escalado | escalado / escalado |
| `automático: estándar` | automatico | automatico / automatico |
| `Puede resolverse` (no decide) | según confianza | escalado / automatico |

El prompt también se ha cambiado: ahora pide *empezar* la respuesta por `automatico` o `escalado`.

**MEJORA 7.** El umbral sale de `config` (`UMBRAL_CONFIANZA = 0.6`) y se compara con `>`, igual que el prompt (`>0.6`). El original usaba `>= 0.60`.

**MEJORA 8.** Si la llamada al modelo falla, el historial incluye el error: `f"Error en la clasificación ({e}), usando confianza: {confianza}"`.

---

### Lección 5 — Nodos de respuesta y escalado

| Nodo | Función | Devuelve |
|---|---|---|
| `escalado` | `preparar_escalado` | `requiere_humano=True` y un mensaje |
| `procesar_humano` | `procesar_respuesta_humano` | `respuesta_final = respuesta_humano` |
| `respuesta_final` | `generar_respuesta_final` | La respuesta del RAG + `"Fuentes consultadas: ..."` |

**MEJORA 10.** Todos los nodos se anotan con `state: HelpdeskState` y `-> dict`, y se corrigen erratas de sus docstrings («Preaparar», «respueta»). Los comentarios originales con erratas se conservan tal cual.

---

### Lección 6 — El grafo

```python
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
```

```text
START → rag → clasificar ─┬─ "respuesta_final" → respuesta_final → END
                          └─ "escalado" → escalado ─┬─ "esperar" → END
                                                    └─ "procesar_humano" → procesar_humano → END
```

- El tercer argumento de `add_conditional_edges` es el `path_map`: traduce lo que devuelve la función de routing a un nodo. `"esperar"` lleva a `END`.
- Flujos observados ✅:
  - Automático: `['rag', 'clasificar', 'respuesta_final']`.
  - Escalado: `['rag', 'clasificar', 'escalado']`, con `requiere_humano=True` y sin respuesta final.

---

### Lección 7 — Checkpointer y continuación humana (MEJORAS 9 y 11)

```python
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
```

```python
        checkpointer = obtener_checkpointer()

        compiled = self.graph.compile(
            checkpointer=checkpointer,
            interrupt_before=["procesar_humano"]
        )
```

- **Checkpointer.** La documentación oficial: *«A checkpointer saves a snapshot of graph state at each super-step, organized into threads»*. Con checkpointer hay que pasar siempre `{"configurable": {"thread_id": ...}}`; la app usa el id del ticket. La documentación describe `SqliteSaver` como almacenamiento local *«for development»*.
- `check_same_thread=False` permite usar la conexión desde otros hilos; la documentación oficial usa este mismo argumento en su ejemplo.
- **MEJORA 9.** El original abría `"helpdesk.db"` relativo a la carpeta desde la que se lanzaba la app: el archivo aparecía allí ✅. Ahora usa `HELPDESK_DB_PATH`.
- **MEJORA 11.** El original abría una conexión nueva en cada `compilar()`, es decir, en cada sesión de la app y en cada «Reconfigurar RAG», y nunca las cerraba. Además, cada `SqliteSaver` tiene su propio bloqueo (`threading.Lock`, comprobado en el código instalado ✅), así que dos sesiones podían escribir a la vez por conexiones distintas. Ahora hay **un** checkpointer por proceso: dos llamadas a `crear_helpdesk()` comparten el mismo ✅. `global _checkpointer` permite modificar la variable del módulo desde la función.

**Cómo continúa un ticket escalado** (comprobado ✅ con el original y con la versión mejorada):

```text
1ª ejecución:   rag → clasificar → escalado → END            get_state: next = ()
update_state(config, {"respuesta_humano": "..."})            get_state: next = ('procesar_humano',)
stream(None, config):   procesar_humano → END                 respuesta_final = respuesta del agente
```

- La documentación dice que, si no se indica `as_node`, LangGraph deduce de qué nodo procede la actualización a partir del historial del checkpoint, y que eso decide qué se ejecuta después. Aquí se observa `next = ('procesar_humano',)`: con la respuesta ya puesta, `decidir_desde_humano` elige esa rama ✅.
- La entrada `None` reanuda desde el último checkpoint.
- 🔀 **`interrupt_before=["procesar_humano"]` no llega a actuar** en este grafo ✅: la primera ejecución ya termina en `END` y, al reanudar con `None`, la ejecución continúa. Además, la documentación oficial dice que las interrupciones estáticas *«are not recommended for human-in-the-loop workflows»* y recomienda la función `interrupt()`. No se cambia, porque exigiría rehacer el grafo y la app (sugerencia no aplicada).

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo creo el helpdesk desde código?

```python
def crear_helpdesk():
    helpdesk = HelpdeskGraph()
    return helpdesk.compilar()
```

Después, `app = crear_helpdesk()` y `app.stream(estado_inicial, config={"configurable": {"thread_id": "TK-1"}}, stream_mode="updates")`.

### ¿Cómo añado la respuesta de un agente a un ticket escalado?

`app.update_state(config, {"respuesta_humano": "texto"})` y después `for _ in app.stream(None, config=config, stream_mode="updates"): ...`. La app lo hace en `continuar_ticket` (1.5).

### ¿Cómo veo el estado guardado de un ticket?

`app.get_state(config).values` (estado) y `.next` (nodos pendientes; `()` si terminó).

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'langgraph.checkpoint.sqlite'` ✅ | Falta el paquete. | `pip install -r requirements.txt` (incluye `langgraph-checkpoint-sqlite`). |
| `helpdesk.db` aparece en otra carpeta ✅ | Ruta relativa del original. | Versión numerada (MEJORA 9). |
| Un ticket que debía escalarse se responde solo ✅ | Interpretación del original. | Versión numerada (MEJORA 6). |
| El usuario recibe «Error interno en la búsqueda…» | El original podía clasificar el error como automático. | Versión numerada (MEJORA 5). |
| Error al invocar sin `thread_id` ⚠️ | Con checkpointer, el `thread_id` es obligatorio. | Pasa `config={"configurable": {"thread_id": ...}}`. |

---

## Referencia

### Nodos y funciones de routing

| Nombre en el grafo | Método | Tipo |
|---|---|---|
| `rag` | `procesar_rag` | Nodo |
| `clasificar` | `clasificar_con_contexto` | Nodo |
| `escalado` | `preparar_escalado` | Nodo |
| `respuesta_final` | `generar_respuesta_final` | Nodo |
| `procesar_humano` | `procesar_respuesta_humano` | Nodo |
| — | `decidir_desde_clasificacion` | Routing: `"respuesta_final"` / `"escalado"` |
| — | `decidir_desde_humano` | Routing: `"procesar_humano"` / `"esperar"` |

### Métodos de un grafo compilado usados por el proyecto

| Método | Qué hace |
|---|---|
| `stream(estado, config, stream_mode="updates")` | Ejecuta y emite `{nodo: actualización}` tras cada paso. |
| `get_state(config)` | Instantánea más reciente: `.values`, `.next`. |
| `update_state(config, valores)` | Checkpoint nuevo con valores cambiados. |
| `stream(None, config, ...)` | Reanuda desde el último checkpoint. |

### Parámetros de `compile`

| Parámetro | Valor | Efecto |
|---|---|---|
| `checkpointer` | `SqliteSaver(conn)` | Guarda el estado por `thread_id`. |
| `interrupt_before` | `["procesar_humano"]` | Pausa estática; aquí no llega a actuar ✅. |

---

## Explicación

### ¿Por qué buscar antes de clasificar?

Porque la decisión de responder o escalar depende de si la base de conocimiento tiene información suficiente. Sin buscar, el clasificador no tendría con qué juzgar.

### ¿Por qué escalar sin modelo cuando no hay fuentes?

Porque sin fuentes no hay información fiable que dar. Preguntar al modelo solo añade coste y el riesgo de responder automáticamente con un mensaje de error.

### ¿Por qué decidir por la primera palabra?

Porque la justificación puede contener la otra palabra («escalado: no es automático…»). Pedir que la respuesta empiece por la decisión y leer solo esa palabra evita la ambigüedad. Ante la duda, se escala.

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Guardar el estado entre ejecuciones | Checkpointer + `thread_id` |
| Que una persona complete un ticket | `update_state` + `stream(None, ...)` (este proyecto) o `interrupt()` (recomendado por la documentación) |
| Pausar para depurar | `interrupt_before` / `interrupt_after` |
| Una decisión del modelo sin ambigüedad | Pedir una palabra inicial fija, o salida estructurada |

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| 1 | Se pidió usar DeepSeek. | `ChatDeepSeek`; `ChatOpenAI` comentado. | Lecciones 1 y 3 |
| 2 | `from config import *`; `Dict` y `Any` sin usar. | Imports explícitos. | Lección 1 |
| 3 | `contexto_rag` guardaba la respuesta, no el contexto. | `resultado["contexto"]`. | Lección 3 |
| 4 | f-string con comillas anidadas (Python ≥ 3.12) y f sin variables. | Comillas simples; sin f. | Lección 3 |
| 5 | Errores del RAG podían clasificarse como automáticos. | Sin fuentes → escalado sin modelo. | Lección 4 |
| 6 | «escalado: no es automático» se leía como automático ✅. | Primera palabra + regla prudente; prompt ajustado. | Lección 4 |
| 7 | Umbral `>= 0.60` frente a `>0.6` del prompt. | `> UMBRAL_CONFIANZA`. | Lección 4 |
| 8 | El error de clasificación no quedaba registrado. | Error en el historial. | Lección 4 |
| 9 | `helpdesk.db` relativo a la carpeta actual ✅. | `HELPDESK_DB_PATH`. | Lección 7 |
| 10 | Sin anotaciones; erratas en docstrings. | `state: HelpdeskState`, `-> dict` / `-> str`; erratas corregidas. | Lección 5 |
| 11 | Una conexión SQLite nueva (sin cerrar) por sesión y por reconfiguración. | Un único checkpointer por proceso (`obtener_checkpointer`) ✅. | Lección 7 |

### Lo que este documento no cubre

- La función `interrupt()` y `Command(resume=...)`: solo se mencionan como alternativa recomendada.
- La interfaz que llama al grafo: ver 1.5.

### Observaciones sobre el archivo

- **Rutas:** `helpdesk.db` sale ahora de `config` (`RAIZ`).
- **Claves:** no lleva `load_dotenv()`; las claves las carga `setup_rag` al importarse desde la app.
- El `interrupt_before` no tiene efecto en este flujo (Lección 7).
- La conexión SQLite (una por proceso, MEJORA 11) no se cierra explícitamente; vive lo que dura el proceso de la app.
- Si el RAG falla al generar la respuesta, el resultado llega sin fuentes y el ticket se escala (MEJORA 5 de este módulo y MEJORA 9 de 1.3) ✅: flujo `rag → clasificar → escalado`.
- Los archivos `helpdesk.db*` del repositorio contienen checkpoints de ejecuciones anteriores; no se han modificado (las pruebas usaron una carpeta temporal).

---

## Autoevaluación

1. ¿En qué orden se ejecutan los nodos para un ticket automático?
2. ¿Qué guarda el checkpointer y para qué sirve el `thread_id`?
3. ¿Cómo continúa la app un ticket escalado?
4. ¿Por qué `interrupt_before` no llega a actuar en este grafo?
5. ¿Qué recomienda la documentación para *human-in-the-loop*?
6. ¿Qué guardaba el original en `contexto_rag` y qué guarda ahora?
7. ¿Por qué el original clasificaba «escalado: no es automático» como automático?
8. ¿Qué ocurre ahora si el RAG no devuelve fuentes?
9. ¿Qué paquete hace falta para `SqliteSaver`?
10. ¿Por qué `historial` acumula los mensajes de todos los nodos?

### Respuestas

1. `rag` → `clasificar` → `respuesta_final`.
2. Una instantánea del estado tras cada paso; el `thread_id` separa el estado de cada ticket.
3. Con `update_state(config, {"respuesta_humano": ...})` y después `stream(None, config, ...)`, que ejecuta `procesar_humano`.
4. Porque la primera ejecución termina en `END` y, al reanudar con `None`, la ejecución continúa sin pausar.
5. La función `interrupt()`; las interrupciones estáticas se recomiendan para depurar.
6. La respuesta generada; ahora, los fragmentos recuperados.
7. Porque buscaba `"automatico"` en cualquier parte de la respuesta y antes que `"escalado"`.
8. Se escala directamente, sin llamar al modelo.
9. `langgraph-checkpoint-sqlite`.
10. Porque está declarado como `Annotated[List[str], add]`: el reducer `add` concatena las listas.

---

## Resumen

| Concepto | En una línea |
|---|---|
| `HelpdeskState` | Estado del ticket; `historial` se acumula con `add`. |
| Flujo | RAG → clasificar → respuesta automática o escalado. |
| Clasificación | Primera palabra, regla prudente y umbral 0.6. |
| Checkpointer | Un `SqliteSaver` por proceso en `HELPDESK_DB_PATH`, un hilo por ticket. |
| Continuación humana | `update_state` + `stream(None, ...)`. |
| `interrupt_before` | Presente, pero sin efecto en este flujo. |

---

## Fuentes consultadas

- Persistencia: https://docs.langchain.com/oss/python/langgraph/persistence y https://docs.langchain.com/oss/python/langgraph/checkpointers
- Interrupciones: https://docs.langchain.com/oss/python/langgraph/interrupts
- Time travel (`update_state`, `as_node`): https://docs.langchain.com/oss/python/langgraph/use-time-travel
- Streaming: https://docs.langchain.com/oss/python/langgraph/streaming
- Graph API (estado, reducers, aristas condicionales): https://docs.langchain.com/oss/python/langgraph/graph-api
- DeepSeek: https://python.langchain.com/docs/integrations/chat/deepseek, que redirige a https://docs.langchain.com/oss/python/integrations/chat/deepseek
- Archivos de origen:
  - `Tema4/helpdesk_system/graph.py` (original)
  - `Tema4/helpdesk_system/1.4_graph.py` (versión comentada)
  - `Tema4/helpdesk_system/1.4_graph_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
