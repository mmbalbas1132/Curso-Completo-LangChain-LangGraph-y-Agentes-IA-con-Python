# 4.3 Reducers con `Annotated` en LangGraph: el historial `logs`

> **Cómo usar este texto.** Léelo con el script abierto al lado. El *Tutorial* recorre el código bloque a bloque y se centra en lo nuevo: la clave `logs` con su reducer. La *Guía práctica* y la *Referencia* sirven para consultar. La *Explicación* responde a los "¿por qué?".
>
> **Procede de:** `Tema4/annotated_types_langgraph.py` (original, sin numerar; orden de estudio asignado: 4.3). Versiones generadas: `Tema4/4.3_annotated_types_langgraph.py` (comentada) y `Tema4/4.3_annotated_types_langgraph_limpio.py` (limpia). El original no se ha modificado.
>
> **Versión mejorada.** A petición del usuario, las versiones generadas usan **DeepSeek** (`ChatDeepSeek`) como modelo de chat en lugar de OpenAI (`MEJORA 1`). Las líneas de `ChatOpenAI` se conservan **comentadas**. La transcripción de audio sigue usando OpenAI (Whisper), porque DeepSeek no admite entrada de audio (ver *Explicación*). Además, por la regla de claves, se han añadido `from dotenv import load_dotenv` y `load_dotenv()`. La tabla completa está en *Explicación → Cambios respecto al original*. El script no usa rutas a archivos del proyecto, así que no necesita `RAIZ`.
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del script y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con langgraph 1.2.24, langchain-core 1.8.4, langchain-openai 1.8.5, langchain-deepseek 1.2.1, openai 3.59.0, python-dotenv 1.2.4 y Python 3.14.4.
>
> **Sobre las ejecuciones.** El script necesita claves de API (DeepSeek para el chat y OpenAI para el audio), así que **no se ha ejecutado contra el modelo real** y aquí no se describe ninguna respuesta real del modelo. El grafo se ha ejecutado con un **modelo simulado** que devuelve textos fijos. Eso basta para comprobar el mecanismo del reducer, que no depende del modelo. La transcripción con Whisper y el diálogo de archivos no se han ejecutado.

---

## Antes de empezar

### Qué vas a aprender

- Qué es un **reducer** y cómo decide LangGraph la forma de mezclar lo que devuelve un nodo con el estado.
- Qué hace `Annotated[list[str], add]` y por qué hace que una lista **se acumule** en lugar de sustituirse.
- Cómo usar un reducer para llevar un **historial** (`logs`) de los pasos del grafo.
- Qué pasa si quitas el reducer o devuelves el tipo equivocado (comprobado ✅).
- Cómo cambiar el proveedor del modelo de chat (OpenAI → DeepSeek) sin tocar los nodos.

### Qué necesitas

- Python con `langgraph`, `langchain-deepseek`, `openai` y `python-dotenv` instalados (`langchain-openai` solo si vuelves a usar `ChatOpenAI`).
- La variable `DEEPSEEK_API_KEY` en el archivo `.env` de la raíz del curso, para el modelo de chat. `OPENAI_API_KEY` solo hace falta si vas a transcribir audio o vídeo. El script las lee con `load_dotenv()`; no hace falta tocar el `.env` desde el código.
- Un entorno gráfico: el script abre una ventana de `tkinter` para elegir el archivo ⚠️.
- Saber qué es un grafo de LangGraph con estado, nodos y aristas (aquí se repasa en la Lección 5).

### Mapa del tema

```text
Tema4/
├── 4.1  primer_programa_langgraph        → primer grafo
├── 4.2  procesador_reuniones_langgraph   → procesador de reuniones (5 nodos)
└── 4.3  annotated_types_langgraph        → el mismo tipo de procesador + clave 'logs' con reducer  ← ESTE DOCUMENTO
```

### Glosario

| Término | Definición |
|---|---|
| **Estado** | Diccionario que recorre el grafo. Cada nodo lo recibe y devuelve cambios. |
| **Esquema del estado** | Declaración de las claves del estado y sus tipos; aquí, la clase `State`. |
| **`TypedDict`** | Clase de `typing` para declarar un diccionario con claves y tipos fijos. Python no comprueba esos tipos al ejecutar. |
| **Actualización parcial** | Lo que devuelve un nodo: un diccionario con **solo** las claves que cambia. |
| **Reducer** | Función `reducer(izquierda, derecha)` que decide el nuevo valor de una clave. *Izquierda* es el valor actual; *derecha*, lo que devuelve el nodo. |
| **Reducer por defecto** | El que usa una clave sin `Annotated`: **sustituye** el valor anterior por el nuevo. |
| **`Annotated[T, x]`** | Tipo `T` con un dato extra `x` pegado. LangGraph usa ese dato extra como reducer de la clave. |
| **`operator.add`** | Función de la biblioteca estándar: `add(a, b)` equivale a `a + b`. Con listas, concatena. |
| **Concatenar** | Unir dos listas en una: `[1] + [2]` da `[1, 2]`. |
| **Nodo** | Función que hace un paso del grafo. |
| **Arista** | Transición de un nodo a otro (`add_edge`). |
| **`START` / `END`** | Nodos virtuales de entrada y salida del grafo. |
| **`ChatDeepSeek`** | Clase del paquete `langchain-deepseek` que envuelve el modelo de chat de DeepSeek. Se usa igual que `ChatOpenAI` (`.invoke`). |
| **`load_dotenv()`** | Función de `python-dotenv` que carga las variables del archivo `.env` como variables de entorno. |
| **Whisper** | Modelo de OpenAI para transcribir audio, usado aquí con el SDK `openai` (no con LangChain). |

---

## Tutorial

### Preparación

Comprueba que tienes la clave en el `.env` de la raíz del curso. Después lanza el script desde la raíz:

```bash
python Tema4/4.3_annotated_types_langgraph_limpio.py
```

Se abre un diálogo para elegir un archivo de texto (`.txt`, `.md`) o de audio/vídeo. Necesitas entorno gráfico.

---

### Lección 1 — Importaciones

**Objetivo:** ver qué trae el script. Respecto a un grafo básico, lo nuevo es `Annotated` y `add`.

```python
from langgraph.graph import StateGraph, START, END
# from langchain_openai import ChatOpenAI
# Modelo de chat de DeepSeek en lugar de OpenAI (necesita DEEPSEEK_API_KEY en el .env).
from langchain_deepseek import ChatDeepSeek
from typing import TypedDict, List, Annotated
import os
from tkinter import Tk, filedialog
import openai
from operator import add
from dotenv import load_dotenv
```

| Código | Qué hace y por qué |
|---|---|
| `StateGraph, START, END` | Constructor del grafo y nodos virtuales de entrada y salida. |
| `# from langchain_openai import ChatOpenAI` | Import original de OpenAI, **comentado**: no se ejecuta. Se deja para volver a OpenAI fácilmente. |
| `ChatDeepSeek` | **MEJORA 1.** Modelo de chat de DeepSeek envuelto por LangChain. Sustituye a `ChatOpenAI`. |
| `TypedDict, List, Annotated` | Para declarar el esquema del estado. `Annotated` sirve para pegar el reducer a una clave. |
| `os` | Solo se usa para obtener la extensión del archivo elegido. |
| `Tk, filedialog` | Diálogo de selección de archivo (biblioteca estándar) ⚠️. |
| `openai` | SDK de OpenAI, usado directamente para la transcripción. Se mantiene activo (Lección 6). |
| `add` | `operator.add`: la función que hará de reducer. |
| `load_dotenv` | **Añadido** respecto al original: carga las claves del `.env`. |

**Puntos clave**

- `add` no se llama nunca directamente en el script: se le pasa a LangGraph dentro de `Annotated` y LangGraph la usa.
- La documentación oficial importa `Annotated` de `typing` y `TypedDict` de `typing_extensions`. El script importa los dos de `typing` y funciona igual ✅.

---

### Lección 2 — Claves y modelo

**Objetivo:** cargar la clave antes de crear el modelo.

```python
# Carga las claves del .env de la raíz del curso (debe ir antes de crear modelos).
# DEEPSEEK_API_KEY para el chat; OPENAI_API_KEY solo para transcribir audio con Whisper.
load_dotenv()

# Configuración
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.3)
```

| Código | Qué hace y por qué |
|---|---|
| `load_dotenv()` | Lee el `.env` y carga sus variables (aquí, `DEEPSEEK_API_KEY` y `OPENAI_API_KEY`) como variables de entorno. Busca el `.env` desde la carpeta del script hacia arriba, así que encuentra el de la raíz. No sobrescribe variables ya definidas en el sistema. |
| `# llm = ChatOpenAI(...)` | Línea original, **comentada**: no se ejecuta. |
| `ChatDeepSeek(...)` | **MEJORA 1.** Crea **un** modelo de DeepSeek que comparten los cinco nodos. `model="deepseek-chat"` es el modelo general; `temperature=0.3` se conserva del original y pide respuestas poco variables 📘. La clave se lee de `DEEPSEEK_API_KEY`. |

**Puntos clave**

- Cambiar de proveedor solo afecta a **dos líneas** (import y creación de `llm`). Los nodos siguen llamando a `llm.invoke(prompt)` y leyendo `response.content` sin cambios ✅ (ejecutado con modelo simulado).
- La documentación oficial cita también `deepseek-reasoner`, que *"does not support tool calling or structured output"*. Este script no usa ninguna de las dos cosas, pero se mantiene `deepseek-chat`, el modelo general.
- `load_dotenv()` va **antes** de `ChatDeepSeek(...)`. Sin `DEEPSEEK_API_KEY`, la creación falla con `ValidationError: ... If using default api base, DEEPSEEK_API_KEY must be set.` ✅. (El original, sin `load_dotenv()`, fallaba igual con OpenAI: `openai.OpenAIError: Missing credentials` ✅.)
- Con `load_dotenv()`, las versiones generadas cargan las dos claves aunque se lancen desde otra carpeta ✅ (se comprobó que las variables existen, sin leer su valor).

---

### Lección 3 — El estado y el reducer (lo esencial de este tema)

**Objetivo:** entender cómo una clave con reducer **acumula** valores.

```python
# Definición del Estado
class State(TypedDict):
    notes: str
    participants: List[str]
    topics: List[str]
    action_items: List[str]
    minutes: str
    summary: str
    # Reducer operator.add: las listas que devuelven los nodos se concatenan, no se sustituyen.
    logs: Annotated[list[str], add]
```

#### Cómo mezcla LangGraph lo que devuelve un nodo

Un nodo no devuelve el estado entero: devuelve una **actualización parcial** con solo las claves que cambia. Para cada una de esas claves, LangGraph llama a su **reducer**:

```text
nuevo_valor = reducer(izquierda = valor actual en el estado,
                      derecha   = valor que devuelve el nodo)
```

La documentación oficial lo resume así: *"Each key has its own reducer"* y *"With no reducer, updates overwrite the previous value"*.

| Clave | ¿Reducer? | Qué ocurre cuando un nodo la devuelve |
|---|---|---|
| `notes`, `participants`, `topics`, `action_items`, `minutes`, `summary` | No (por defecto) | El valor nuevo **sustituye** al anterior. |
| `logs` | Sí: `add` | `estado['logs'] + lo_que_devuelve_el_nodo` → la lista **crece**. |

#### El historial paso a paso ✅

```text
estado inicial          logs = []
extract_participants →  devuelve ['Paso 1 completado']
                        logs = [] + ['Paso 1 completado']
identify_topics      →  devuelve ['Paso 2 completado']
                        logs = ['Paso 1 completado', 'Paso 2 completado']
extract_actions      →  devuelve ['Paso 3 completado']
                        logs = ['Paso 1 completado', 'Paso 2 completado', 'Paso 3 completado']
generate_minutes     →  no devuelve 'logs'  → no cambia
create_summary       →  no devuelve 'logs'  → no cambia
```

#### Qué pasa si cambias algo ✅

Comprobado con un grafo mínimo de dos nodos que devuelven `["Paso 1"]` y `["Paso 2"]`:

| Variante | Resultado final de `logs` |
|---|---|
| `logs: Annotated[list[str], add]` (como el script) | `['Paso 1', 'Paso 2']` |
| `logs: list[str]` (sin reducer) | `['Paso 2']`: cada nodo **sustituye** al anterior |
| Con reducer, pero sin `logs` en el estado inicial | `['Paso 1', 'Paso 2']` |
| Con reducer, y el nodo devuelve `"Paso"` (un `str`, no una lista) | `TypeError: can only concatenate list (not "str") to list` |
| Con reducer y estado inicial `logs: ["inicial"]` (script completo, modelo simulado) | `['inicial', 'Paso 1 completado', 'Paso 2 completado', 'Paso 3 completado']` |

**Puntos clave**

- El reducer se elige **en el esquema**, no en los nodos. Los nodos solo devuelven su trocito.
- Con `add`, el nodo debe devolver una **lista** (`["Paso 1 completado"]`), aunque tenga un solo elemento.
- `List[str]` (de `typing`) y `list[str]` (nativo) significan lo mismo; el script mezcla ambos estilos 📘.

---

### Lección 4 — Los nodos

**Objetivo:** ver cómo cada nodo devuelve su actualización parcial y su mensaje de `logs`.

Los tres nodos extractores siguen el mismo patrón. Este es el primero:

```python
def extract_participants(state: State) -> State:
    """Extrae los participantes de la reunión."""
    prompt = f"""
    De las siguientes notas de reunión, extrae SOLO los nombres de los participantes.
    
    Notas: {state['notes']}
    
    Responde ÚNICAMENTE con una lista de nombres separados por comas, sin explicaciones adicionales.
    Ejemplo: Juan García, María López, Carlos Ruiz
    """
    
    response = llm.invoke(prompt)
    # Respuesta 'a, b, c' -> lista sin espacios ni elementos vacíos.
    participants = [p.strip() for p in response.content.split(',') if p.strip()]
    
    print(f"✓ Participantes extraídos: {len(participants)} personas")
    
    return {
        'participants': participants,
        'logs': ["Paso 1 completado"]
    }
```

| Código | Qué hace y por qué |
|---|---|
| `prompt = f"""..."""` | Construye el texto para el modelo e inserta las notas con `{state['notes']}`. |
| `llm.invoke(prompt)` | Llama al modelo. El script lee el texto de la respuesta con `response.content` 📘. |
| `split(',')` + `strip()` + `if p.strip()` | Parte la respuesta por comas, quita espacios y descarta elementos vacíos. |
| `return {'participants': ..., 'logs': [...]}` | Actualización parcial: una clave **sin** reducer (se sustituye) y `logs` (se acumula). |

Los cinco nodos:

| Nodo | Separador | Devuelve | ¿Escribe en `logs`? |
|---|---|---|---|
| `extract_participants` | `,` | `participants` | Sí: `"Paso 1 completado"` |
| `identify_topics` | `;` | `topics` | Sí: `"Paso 2 completado"` |
| `extract_actions` | `\|` | `action_items` | Sí: `"Paso 3 completado"` |
| `generate_minutes` | — | `minutes` | **No** |
| `create_summary` | — | `summary` | **No** |

`extract_actions` tiene un caso especial: si la respuesta contiene `"No se identificaron"`, la lista de acciones queda vacía.

```python
    # Si el modelo indica que no hay acciones, la lista queda vacía.
    if "No se identificaron" in response.content:
        action_items = []
    else:
        action_items = [a.strip() for a in response.content.split('|') if a.strip()]
```

`generate_minutes` convierte las listas en texto antes de pedir la minuta:

```python
    # Une las listas en texto para el prompt (este nodo y el siguiente no escriben en 'logs').
    participants_str = ", ".join(state['participants'])
    topics_str = "\n• ".join(state['topics'])
    actions_str = "\n• ".join(state['action_items']) if state['action_items'] else "No se definieron acciones específicas"
```

`create_summary` no recibe la minuta: solo los tres primeros participantes, el primer tema y el **número** de acciones (ver el archivo completo).

**Puntos clave**

- 🔀 Los nodos se anotan con `-> State`, pero devuelven una actualización parcial. La documentación oficial muestra nodos que devuelven diccionarios con solo las claves que cambian, sin anotar el retorno. Python no comprueba la anotación y el script funciona ✅, pero es engañosa.
- El historial final tiene **tres** mensajes aunque el grafo tenga **cinco** nodos, porque los dos últimos no escriben en `logs` ✅.
- Los prompts piden límites ("3-5 temas", "máximo 150 palabras", "MÁXIMO 2 líneas (30 palabras)") que el código no comprueba.

---

### Lección 5 — El grafo

**Objetivo:** conectar los cinco nodos en secuencia.

```python
def create_workflow():
    """Crea y configura el workflow de LangGraph."""
    workflow = StateGraph(State)
    
    # Agregar todos los nodos
    workflow.add_node("extract_participants", extract_participants)
    workflow.add_node("identify_topics", identify_topics)
    workflow.add_node("extract_actions", extract_actions)
    workflow.add_node("generate_minutes", generate_minutes)
    workflow.add_node("create_summary", create_summary)
    
    # Configurar flujo secuencial
    workflow.add_edge(START, "extract_participants")
    workflow.add_edge("extract_participants", "identify_topics")
    workflow.add_edge("identify_topics", "extract_actions")
    workflow.add_edge("extract_actions", "generate_minutes")
    workflow.add_edge("generate_minutes", "create_summary")
    workflow.add_edge("create_summary", END)
    
    return workflow.compile()
```

| Código | Qué hace y por qué |
|---|---|
| `StateGraph(State)` | Crea el constructor del grafo con el esquema; con él van los reducers. |
| `add_node(nombre, función)` | Registra cada nodo. |
| `add_edge(a, b)` | Transición fija de `a` a `b`. `START` entrega la entrada al primer nodo; `END` marca el final. |
| `compile()` | Comprueba la estructura y devuelve el grafo ejecutable. Hay que compilar antes de invocar. |

```text
START → extract_participants → identify_topics → extract_actions
      → generate_minutes → create_summary → END
```

---

### Lección 6 — Transcripción con Whisper

**Objetivo:** convertir audio o vídeo en texto antes de entrar al grafo.

La función `transcribe_media_direct` usa el SDK `openai` directamente, no LangChain. **Esta parte sigue en OpenAI** aunque el chat sea DeepSeek (ver *Explicación → ¿Por qué la transcripción sigue en OpenAI?*):

```python
        # La transcripción sigue en OpenAI: DeepSeek no admite entrada de audio.
        client = openai.OpenAI()  # Usa OPENAI_API_KEY del entorno
        
        with open(file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="es",  # Español
                prompt="Esta es una reunión de trabajo en español con múltiples participantes.",
                response_format="text"
            )
```

- La clave `OPENAI_API_KEY` llega del `.env` gracias a `load_dotenv()` (Lección 2). Si solo procesas archivos de texto, esta clave no se usa.
- ⚠️ Los parámetros de `client.audio.transcriptions.create` son de la API de OpenAI, no de LangChain. No se han contrastado con las fuentes permitidas, y esta parte no se ha ejecutado.
- Si algo falla, la función **no** lanza el error: devuelve el texto `"Error: ..."`, que el programa procesa como si fueran las notas.

---

### Lección 7 — Procesar y mostrar

**Objetivo:** crear el estado inicial, invocar el grafo y ver el historial.

```python
    # Estado inicial: 'logs' empieza vacía y el reducer le irá añadiendo mensajes.
    initial_state = {
        'notes': notes,
        'participants': [],
        'topics': [],
        'action_items': [],
        'minutes': '',
        'summary': '',
        'logs': []
    }
```

`app.invoke(initial_state)` ejecuta el grafo y devuelve el **estado final completo**: las siete claves ✅. `display_results` imprime cada parte y, al final, la lista `logs`:

```python
    # Historial acumulado por el reducer: un mensaje por cada nodo que escribió en 'logs'.
    print(result['logs'])
```

Salida de esa línea con el modelo simulado ✅:

```text
['Paso 1 completado', 'Paso 2 completado', 'Paso 3 completado']
```

---

### Lección 8 — El programa principal

**Objetivo:** elegir el archivo y lanzar todo.

```text
compilar grafo → diálogo de archivo ─┬─ cancelado          → "No se seleccionó archivo." y SystemExit(0)
                                     ├─ audio/vídeo        → transcribe_media_direct
                                     └─ otro (txt, md...)  → leer como texto UTF-8
                → process_meeting_notes → display_results
```

- `Tk().withdraw()` oculta la ventana principal vacía de `tkinter` ⚠️.
- Las extensiones de audio/vídeo están en `media_exts`. Cualquier otra extensión se lee como texto con `errors="ignore"`, que descarta los bytes que no se puedan decodificar.
- Todo va dentro de `if __name__ == "__main__":`, así que no se ejecuta si importas el módulo.

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo acumulo valores en una clave del estado?

Pega un reducer a la clave con `Annotated` y devuelve **listas** desde los nodos. Fragmento en la **forma oficial** (la documentación importa `Annotated` por separado; el script lo importa en la misma línea que `TypedDict` y `List`):

```python
from typing import Annotated
from operator import add

class State(TypedDict):
    logs: Annotated[list[str], add]
```

### ¿Cómo añado un mensaje al historial desde un nodo?

Devuelve la clave con una lista de un elemento, junto a las demás claves que cambie el nodo:

```python
    return {
        'topics': topics,
        'logs': ["Paso 2 completado"]
    }
```

### ¿Cómo pruebo el grafo sin gastar llamadas al modelo?

Sustituye `llm` por un objeto con un método `invoke` que devuelva respuestas fijas. Así se han hecho las comprobaciones ✅ de este documento. Este código **no forma parte del script**: es un script de prueba aparte que se lanza desde la raíz del curso:

```python
import importlib.util
from langchain_core.messages import AIMessage

spec = importlib.util.spec_from_file_location("m", "Tema4/4.3_annotated_types_langgraph_limpio.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

respuestas = iter(["Ana Pérez, Luis Gil", "Presupuesto; Calendario",
                   "Ana revisará el presupuesto | Luis fija fecha",
                   "MINUTA DE PRUEBA", "RESUMEN DE PRUEBA"])

class Fake:
    def invoke(self, prompt):
        return AIMessage(content=next(respuestas))

m.llm = Fake()
app = m.create_workflow()
print(m.process_meeting_notes("notas de prueba", app)["logs"])
```

Al cargar el módulo se crea el `ChatDeepSeek` real (sin llamarlo), así que `DEEPSEEK_API_KEY` debe estar en el `.env`.

### ¿Cómo vuelvo a usar OpenAI?

Descomenta las dos líneas de `ChatOpenAI` y comenta las de `ChatDeepSeek`. En la versión limpia quedaría así (el resto del script no cambia):

```text
from langchain_openai import ChatOpenAI
# from langchain_deepseek import ChatDeepSeek
...
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
# llm = ChatDeepSeek(model="deepseek-chat", temperature=0.3)
```

Para el chat necesitarás entonces `OPENAI_API_KEY` en lugar de `DEEPSEEK_API_KEY`.

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `ValidationError: ... DEEPSEEK_API_KEY must be set.` al arrancar ✅ | Falta `DEEPSEEK_API_KEY` en el `.env` (o no se cargó). | Define `DEEPSEEK_API_KEY` en el `.env` de la raíz. |
| `openai.OpenAIError: Missing credentials` al arrancar el original ✅ | El original usa OpenAI y no llama a `load_dotenv()`. | Usa las versiones generadas, que llaman a `load_dotenv()`. |
| `❌ Error en transcripción` con un archivo de audio | Falta `OPENAI_API_KEY`: Whisper sigue usando OpenAI. | Define `OPENAI_API_KEY` en el `.env`, o usa un archivo de texto. |
| La clave no se carga al probar con `python -c` ✅ | En modo interactivo, `load_dotenv()` busca el `.env` desde la carpeta actual. | Prueba desde un script, o lanza desde la raíz del curso. |
| `logs` solo tiene el último mensaje ✅ | La clave se declaró sin reducer (`list[str]`). | Declárala como `Annotated[list[str], add]`. |
| `TypeError: can only concatenate list (not "str") to list` ✅ | Un nodo devolvió `logs` como texto, no como lista. | Devuelve `["mensaje"]`. |
| `logs` tiene 3 mensajes y no 5 ✅ | `generate_minutes` y `create_summary` no escriben en `logs`. | Es lo que hace el archivo; ver Sugerencia 2. |
| Las notas procesadas empiezan por `Error:` | Falló la transcripción y la función devolvió el texto del error. | Revisa el mensaje `❌ Error en transcripción`. |
| El script falla al abrir el diálogo ⚠️ | `tkinter` necesita entorno gráfico. | Ejecútalo en un equipo con escritorio, o prueba el grafo sin diálogo (receta anterior). |

---

## Referencia

### Importaciones

| Importación | Paquete | Uso en el script |
|---|---|---|
| `StateGraph, START, END` | `langgraph` | Grafo y nodos virtuales |
| `ChatDeepSeek` | `langchain-deepseek` | Modelo compartido por los nodos (MEJORA 1) |
| `ChatOpenAI` | `langchain-openai` | **Comentado**; era el modelo del original |
| `TypedDict, List, Annotated` | `typing` (estándar) | Esquema del estado y reducer |
| `add` | `operator` (estándar) | Reducer de `logs` |
| `Tk, filedialog` | `tkinter` (estándar) | Diálogo de archivo |
| `openai` | `openai` | Transcripción con Whisper |
| `os` | estándar | Extensión del archivo |
| `load_dotenv` | `python-dotenv` | Carga de claves (añadido) |

### Claves del estado

| Clave | Tipo | Reducer | Quién la escribe |
|---|---|---|---|
| `notes` | `str` | por defecto (sustituye) | estado inicial |
| `participants` | `List[str]` | por defecto | `extract_participants` |
| `topics` | `List[str]` | por defecto | `identify_topics` |
| `action_items` | `List[str]` | por defecto | `extract_actions` |
| `minutes` | `str` | por defecto | `generate_minutes` |
| `summary` | `str` | por defecto | `create_summary` |
| `logs` | `Annotated[list[str], add]` | `operator.add` (concatena) | estado inicial + nodos 1, 2 y 3 |

### Reducers mencionados en la documentación oficial

| Reducer | Qué hace | ¿Lo usa el script? |
|---|---|---|
| Por defecto | Sustituye el valor anterior por el nuevo. | Sí (seis claves) |
| `operator.add` | Concatena listas. | Sí (`logs`) |
| Función propia `f(left, right)` | Lo que tú programes; por ejemplo, `left + right`. | No |
| `add_messages` | Para claves de mensajes; la documentación indica que `operator.add` *"only appends"* y no puede actualizar un mensaje existente. | No |
| `Overwrite` | Salta el reducer y sustituye el valor (por ejemplo, para vaciarlo). | No |

### Métodos y funciones

| Elemento | Qué hace |
|---|---|
| `StateGraph(State)` | Constructor del grafo con el esquema del estado. |
| `add_node(nombre, fn)` | Añade un nodo. |
| `add_edge(a, b)` | Arista fija de `a` a `b`. |
| `compile()` | Devuelve el grafo ejecutable; obligatorio antes de invocar. |
| `app.invoke(estado)` | Ejecuta el grafo y devuelve el estado final ✅. |
| `llm.invoke(prompt)` | Llama al modelo; el script lee `response.content` 📘. |

### Parámetros del modelo de chat

| Parámetro | `ChatDeepSeek` (activo) | `ChatOpenAI` (comentado) |
|---|---|---|
| `model` | `"deepseek-chat"` | `"gpt-4o-mini"` |
| `temperature` | `0.3` | `0.3` |
| Variable de la clave | `DEEPSEEK_API_KEY` | `OPENAI_API_KEY` |

### Variables del `.env` que usa el script

| Variable | Para qué | ¿Obligatoria? |
|---|---|---|
| `DEEPSEEK_API_KEY` | Modelo de chat (`ChatDeepSeek`) | Sí: sin ella el script no arranca ✅ |
| `OPENAI_API_KEY` | Transcripción con Whisper | Solo para archivos de audio o vídeo |

---

## Explicación

### ¿Por qué hace falta un reducer para el historial?

Porque, sin reducer, cada actualización **sustituye** el valor. Si tres nodos devuelven `logs`, solo sobrevive el último ✅. El reducer `add` cambia esa regla para una sola clave: la nueva lista se **suma** a la que había.

### ¿Por qué el reducer va en el esquema y no en cada nodo?

Porque así los nodos no necesitan saber qué hay ya en `logs`: devuelven solo su mensaje y LangGraph aplica la regla. La documentación oficial lo describe así: los nodos devuelven actualizaciones parciales y LangGraph las aplica a través del reducer de cada clave.

### ¿Por qué `Annotated`?

`Annotated[T, x]` es la forma estándar de Python de añadir un dato extra a un tipo sin cambiar el tipo. El tipo de `logs` sigue siendo `list[str]`; el dato extra (`add`) es lo que LangGraph lee como reducer. Es la sintaxis que usa la documentación oficial.

### ¿Por qué la transcripción sigue en OpenAI?

Porque la página oficial de `ChatDeepSeek` marca *Audio input* como no soportado y no menciona transcripción. Sin un sustituto, comentar `import openai` rompería la opción de procesar audio o vídeo. Por eso solo se ha cambiado el **modelo de chat**, que es lo que usan los cinco nodos.

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Que cada nodo reemplace el valor | Clave sin reducer (`notes: str`) |
| Acumular una lista (historial, resultados) | `Annotated[list[...], add]` |
| Acumular mensajes de chat | `add_messages` (documentación oficial) |
| Una regla de mezcla propia | Una función `f(left, right)` dentro de `Annotated` |
| Reemplazar una clave que tiene reducer | `Overwrite` (documentación oficial) |

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| — | El original no cargaba el `.env` y fallaba al arrancar sin la clave en el sistema ✅. | Se añaden `from dotenv import load_dotenv` y `load_dotenv()` (regla de claves, no es una mejora). | Imports y BLOQUE 1 |
| MEJORA 1 | El usuario pidió usar DeepSeek en lugar de OpenAI. | `from langchain_openai import ChatOpenAI` y `llm = ChatOpenAI(...)` quedan comentadas. Se añaden `from langchain_deepseek import ChatDeepSeek` y `llm = ChatDeepSeek(model="deepseek-chat", temperature=0.3)`. Whisper sigue en OpenAI. | Imports y BLOQUE 1 |

Todo lo demás (nodos, reducer, grafo, transcripción, programa principal) es idéntico al original. Comprobado comparando los AST: además de `load_dotenv`, solo cambian el módulo y la clase importados y la llamada que crea `llm`.

### Lo que este documento no cubre

- `add_messages`, `MessagesState`, `Overwrite` y los reducers propios: solo se mencionan.
- La API de transcripción de OpenAI (Whisper) y `tkinter`: quedan fuera de las fuentes permitidas.
- Los demás archivos del tema (`4.1`, `4.2` y los `.md` de `Tema4/`).
- Ejecución paralela de nodos.

### Observaciones sobre el archivo

- **Claves:** el original no llamaba a `load_dotenv()` y fallaba al arrancar sin la variable en el sistema ✅. Se han añadido `from dotenv import load_dotenv` y `load_dotenv()` en las dos versiones generadas.
- **Proveedor:** el original usa OpenAI para todo. Las versiones generadas usan DeepSeek para el chat (MEJORA 1) y siguen usando OpenAI para el audio, así que pueden necesitar las dos claves.
- Las respuestas de `deepseek-chat` pueden diferir de las de `gpt-4o-mini` (formato, separadores, longitud). No se ha probado con el modelo real ⚠️. El troceado con `split()` depende de que el modelo respete los separadores pedidos.
- **Rutas:** el script no contiene rutas absolutas ni rutas a archivos del proyecto; no hacía falta `RAIZ`.
- 🔀 **Anotación de los nodos:** `-> State` no coincide con lo que devuelven (actualizaciones parciales).
- **Historial incompleto:** solo los pasos 1 a 3 escriben en `logs`; la minuta y el resumen no dejan registro.
- 🔀 **Prompt de `extract_actions`:** dice *"Una acción por línea"* y también *"separadas por |"*; el código solo parte por `|`.
- La comprobación `"No se identificaron" in response.content` distingue mayúsculas.
- Los límites de los prompts (3-5 temas, 150 palabras, 30 palabras) no se comprueban en código.
- Si falla la transcripción, el texto `"Error: ..."` se procesa como notas.
- `print(f"✓ Resumen creado")` es un f-string sin variables.
- Conviven `List[str]` y `list[str]` en el mismo `State`.
- Todas estas observaciones están en las **SUGERENCIAS** de la versión comentada. Solo el cambio a DeepSeek está aplicado (MEJORA 1); las demás siguen con "No lo aplico".

---

## Autoevaluación

1. ¿Qué devuelve un nodo de LangGraph: el estado completo o una actualización parcial?
2. ¿Qué hace el reducer por defecto con una clave?
3. ¿Qué significa `Annotated[list[str], add]` en el `State`?
4. Si `logs` vale `["Paso 1 completado"]` y un nodo devuelve `{'logs': ["Paso 2 completado"]}`, ¿cuál es el nuevo valor?
5. ¿Qué pasaría con `logs` si se declarara como `list[str]` sin `Annotated`?
6. ¿Por qué el nodo devuelve `["Paso 1 completado"]` y no `"Paso 1 completado"`?
7. ¿Cuántos mensajes tiene `logs` al final de una ejecución y por qué no cinco?
8. En la versión mejorada, ¿qué líneas cambian para usar DeepSeek y por qué la transcripción sigue en OpenAI?
9. ¿Qué discrepancia hay entre la anotación `-> State` de los nodos y lo que devuelven?
10. ¿Qué reducer recomienda la documentación oficial para una clave de mensajes de chat?

### Respuestas

1. Una actualización parcial: solo las claves que cambia.
2. Sustituye el valor anterior por el nuevo.
3. Que `logs` es una lista de textos cuyo reducer es `operator.add`: las actualizaciones se concatenan.
4. `["Paso 1 completado", "Paso 2 completado"]`.
5. Cada nodo sustituiría la lista y al final solo quedaría el último mensaje (`["Paso 3 completado"]`).
6. Porque `add` concatena listas; con un `str` LangGraph lanza `TypeError` ✅.
7. Tres, porque `generate_minutes` y `create_summary` no devuelven `logs`.
8. El import (`ChatDeepSeek` en lugar de `ChatOpenAI`) y la creación de `llm` (`ChatDeepSeek(model="deepseek-chat", temperature=0.3)`). La transcripción sigue en OpenAI porque `ChatDeepSeek` no admite entrada de audio.
9. `-> State` sugiere un estado completo, pero los nodos devuelven solo algunas claves. Python no lo comprueba, así que funciona.
10. `add_messages`.

---

## Resumen

| Concepto | En una línea |
|---|---|
| Estado | Diccionario declarado con `TypedDict` que recorre el grafo. |
| Actualización parcial | Cada nodo devuelve solo las claves que cambia. |
| Reducer | Función `(actual, nuevo) → resultado` que decide cómo se mezcla cada clave. |
| Reducer por defecto | Sustituye. |
| `Annotated[list[str], add]` | Pega `operator.add` a la clave: las listas se concatenan. |
| `logs` | Historial de pasos acumulado por el reducer. |
| Tipo devuelto con `add` | Siempre una lista, aunque tenga un solo elemento. |
| `ChatDeepSeek` | Modelo de chat de DeepSeek; sustituye a `ChatOpenAI` cambiando solo dos líneas. |
| `load_dotenv()` | Carga `DEEPSEEK_API_KEY` (y `OPENAI_API_KEY` para el audio) del `.env` antes de crear el modelo. |
| Grafo | Cinco nodos en secuencia de `START` a `END`. |

---

## Fuentes consultadas

- Documentación oficial de LangGraph (Graph API):
  - https://docs.langchain.com/oss/python/langgraph/graph-api — secciones *State*, *Reducers*, *Default reducer*, *Custom reducers*, *Overwrite*, *Nodes*, *START node*, *END node*, *Normal edges*, *Compiling your graph*, *Using messages in your graph*.
  - https://docs.langchain.com/oss/python/langgraph/use-graph-api — *Define shared state* y *Choose control flow*.
  - https://python.langchain.com/docs/langgraph redirige a https://docs.langchain.com/oss/python/langgraph/overview (no se usó como fuente).
- Documentación oficial de la integración con DeepSeek: https://python.langchain.com/docs/integrations/chat/deepseek, que redirige a https://docs.langchain.com/oss/python/integrations/chat/deepseek (paquete, import, `DEEPSEEK_API_KEY`, modelos y tabla de capacidades).
- Archivos de origen:
  - `Tema4/annotated_types_langgraph.py` (original)
  - `Tema4/4.3_annotated_types_langgraph.py` (versión comentada)
  - `Tema4/4.3_annotated_types_langgraph_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
