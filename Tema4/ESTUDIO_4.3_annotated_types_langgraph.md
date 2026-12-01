# 4.3 Reducers con `Annotated` en LangGraph: el historial `logs`

> **Cómo usar este texto.** Léelo con el script abierto al lado. El *Tutorial* recorre el código bloque a bloque y se centra en lo nuevo: la clave `logs` con su reducer. La *Guía práctica* y la *Referencia* sirven para consultar. La *Explicación* responde a los "¿por qué?" y resume los cambios respecto al original.
>
> **Procede de:** `Tema4/annotated_types_langgraph.py` (original, sin numerar; orden de estudio asignado: 4.3). Versiones generadas: `Tema4/4.3_annotated_types_langgraph.py` (comentada) y `Tema4/4.3_annotated_types_langgraph_limpio.py` (limpia). El original no se ha modificado. La versión anterior de estas salidas se conserva como `..._v1`.
>
> **Versión mejorada.** A petición del usuario, las versiones generadas **no son idénticas al original**. Incorporan 12 mejoras (`MEJORA 1` a `MEJORA 12` en la versión comentada): DeepSeek como modelo de chat, troceado robusto de las respuestas, límites comprobados, historial completo y errores con mensajes claros. Además, por la regla de claves, llaman a `load_dotenv()`. El Tutorial explica el código mejorado e indica qué cambia; la tabla completa está en *Explicación → Cambios respecto al original*. El script no usa rutas a archivos del proyecto, así que no necesita `RAIZ`.
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del script y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con langgraph 1.2.24, langchain-core 1.8.4, langchain-openai 1.8.5, langchain-deepseek 1.2.1, openai 3.59.0, python-dotenv 1.2.4 y Python 3.14.4.
>
> **Sobre las ejecuciones.** El script necesita claves de API (DeepSeek para el chat y OpenAI para el audio), así que **no se ha ejecutado contra el modelo real**: aquí no se describe ninguna respuesta real del modelo. Todo se ha comprobado con un **modelo simulado** que devuelve textos fijos, incluido el programa principal completo, con el diálogo de archivos y el cliente de OpenAI también simulados. La transcripción real con Whisper no se ha ejecutado.

---

## Antes de empezar

### Qué vas a aprender

- Qué es un **reducer** y cómo decide LangGraph la forma de mezclar lo que devuelve un nodo con el estado.
- Qué hace `Annotated[list[str], add]` y por qué hace que una lista **se acumule** en lugar de sustituirse.
- Cómo usar un reducer para llevar un **historial** (`logs`) de los pasos del grafo.
- Cómo cambiar el proveedor del modelo de chat (OpenAI → DeepSeek) sin tocar los nodos.
- Cómo hacer más robusto un programa que depende de las respuestas de un modelo: troceado tolerante, límites y errores claros.

### Qué necesitas

- Python con `langgraph`, `langchain-deepseek`, `openai` y `python-dotenv` instalados. Todos están en `requirements.txt`; `langchain-openai` solo hace falta si vuelves a usar `ChatOpenAI`.
- `DEEPSEEK_API_KEY` en el archivo `.env` de la raíz del curso (obligatoria). `OPENAI_API_KEY` solo si vas a transcribir audio o vídeo. El script las lee con `load_dotenv()`.
- Un entorno gráfico: el script abre una ventana de `tkinter` para elegir el archivo ⚠️.
- Saber qué es un grafo de LangGraph con estado, nodos y aristas (se repasa en la Lección 6).

### Mapa del tema

```text
Tema4/
├── 4.1  primer_programa_langgraph        → primer grafo
├── 4.2  procesador_reuniones_langgraph   → procesador de reuniones (5 nodos)
├── 4.3  annotated_types_langgraph        → el mismo tipo de procesador + clave 'logs' con reducer  ← ESTE DOCUMENTO
└── 4.4  control_flujo_langgraph          → aristas condicionales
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
| **`SystemExit`** | Excepción que termina el programa. `SystemExit(1)` indica error; `SystemExit(0)`, fin normal; `SystemExit("texto")` imprime el texto y termina con error. |
| **`None`** | Valor de Python que significa "no hay resultado". |

---

## Tutorial

### Preparación

Comprueba que `DEEPSEEK_API_KEY` está en el `.env` de la raíz del curso. Después lanza el script desde la raíz:

```bash
python Tema4/4.3_annotated_types_langgraph_limpio.py
```

Se abre un diálogo para elegir un archivo de texto (`.txt`, `.md`) o de audio/vídeo.

---

### Lección 1 — Importaciones

**Objetivo:** ver qué trae el script. Respecto a un grafo básico, lo nuevo es `Annotated` y `add`.

```python
from langgraph.graph import StateGraph, START, END
# from langchain_openai import ChatOpenAI
# Modelo de chat de DeepSeek en lugar de OpenAI (necesita DEEPSEEK_API_KEY en el .env).
from langchain_deepseek import ChatDeepSeek
from typing import TypedDict, Annotated
import os
from tkinter import Tk, filedialog, TclError
import openai
from operator import add
from dotenv import load_dotenv
```

| Código | Qué hace y por qué |
|---|---|
| `StateGraph, START, END` | Constructor del grafo y nodos virtuales de entrada y salida. |
| `# from langchain_openai import ChatOpenAI` | Import original, **comentado**: no se ejecuta. Se deja para volver a OpenAI fácilmente. |
| `ChatDeepSeek` | **MEJORA 1.** Modelo de chat de DeepSeek envuelto por LangChain. Sustituye a `ChatOpenAI`. |
| `TypedDict, Annotated` | Para declarar el esquema del estado. `Annotated` sirve para pegar el reducer a una clave. **MEJORA 4:** ya no se importa `List`. |
| `os` | Extensión del archivo elegido y comprobación de las claves. |
| `Tk, filedialog, TclError` | Diálogo de selección de archivo (biblioteca estándar) ⚠️. **MEJORA 12:** `TclError` para avisar si no hay entorno gráfico. |
| `openai` | SDK de OpenAI, usado directamente para la transcripción (Lección 7). |
| `add` | `operator.add`: la función que hará de reducer. |
| `load_dotenv` | Carga las claves del `.env` (regla de claves; el original no la tenía). |

**Puntos clave**

- `add` no se llama nunca directamente en el script: se le pasa a LangGraph dentro de `Annotated` y LangGraph la usa.
- La documentación oficial importa `Annotated` de `typing` y `TypedDict` de `typing_extensions`. El script importa los dos de `typing` y funciona igual ✅.

---

### Lección 2 — Claves, modelo y límites

**Objetivo:** cargar las claves, comprobarlas y crear el modelo.

```python
# Carga las claves del .env de la raíz del curso (debe ir antes de crear modelos).
# DEEPSEEK_API_KEY para el chat; OPENAI_API_KEY solo para transcribir audio con Whisper.
load_dotenv()

# Sin la clave de DeepSeek no se puede crear el modelo: se avisa con un mensaje claro.
if not os.environ.get("DEEPSEEK_API_KEY"):
    raise SystemExit("❌ Falta DEEPSEEK_API_KEY en el archivo .env de la raíz del curso.")

# Configuración
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# Límites que piden los prompts (se comprueban en el código).
MAX_TEMAS = 5
MAX_PALABRAS_MINUTA = 150
MAX_PALABRAS_RESUMEN = 30
```

| Código | Qué hace y por qué |
|---|---|
| `load_dotenv()` | Lee el `.env` y carga sus variables como variables de entorno. Busca el `.env` desde la carpeta del script hacia arriba, así que encuentra el de la raíz. No sobrescribe variables ya definidas en el sistema. |
| `if not os.environ.get("DEEPSEEK_API_KEY")` | **MEJORA 10.** Si falta la clave, termina con un mensaje claro ✅. Sin esta comprobación, `ChatDeepSeek` fallaría con un `ValidationError` largo (`... DEEPSEEK_API_KEY must be set.`) ✅. |
| `# llm = ChatOpenAI(...)` | Línea original, **comentada**: no se ejecuta. |
| `ChatDeepSeek(...)` | **MEJORA 1.** Un modelo de DeepSeek que comparten los cinco nodos. `model="deepseek-chat"` es el modelo general; `temperature=0.3` se conserva del original y pide respuestas poco variables 📘. |
| `MAX_TEMAS`, `MAX_PALABRAS_...` | **MEJORA 7.** Los límites que piden los prompts, en constantes (en mayúsculas por convenio) para comprobarlos en los nodos. |

**Puntos clave**

- Cambiar de proveedor solo afecta a **dos líneas**: el import y la creación de `llm`. Los nodos siguen llamando a `llm.invoke(prompt)` y leyendo `response.content` 📘.
- La documentación oficial cita también `deepseek-reasoner`, que *"does not support tool calling or structured output"*. Este script usa `deepseek-chat`, el modelo general.
- Con `load_dotenv()`, las versiones generadas cargan las claves aunque se lancen desde otra carpeta ✅. El original, sin `load_dotenv()`, falla al arrancar con `openai.OpenAIError: Missing credentials` si la clave no está en el sistema ✅.

---

### Lección 3 — El estado y el reducer (lo esencial de este tema)

**Objetivo:** entender cómo una clave con reducer **acumula** valores.

```python
# Definición del Estado
class State(TypedDict):
    notes: str
    participants: list[str]
    topics: list[str]
    action_items: list[str]
    minutes: str
    summary: str
    # Reducer operator.add: las listas que devuelven los nodos se concatenan, no se sustituyen.
    logs: Annotated[list[str], add]
```

**MEJORA 4:** el original mezclaba `List[str]` (de `typing`) y `list[str]` (nativo). Significan lo mismo; ahora se usa solo `list[str]`.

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
extract_participants →  devuelve ['Paso 1 completado']  → logs = ['Paso 1 completado']
identify_topics      →  devuelve ['Paso 2 completado']  → logs = [..., 'Paso 2 completado']
extract_actions      →  devuelve ['Paso 3 completado']  → logs = [..., 'Paso 3 completado']
generate_minutes     →  devuelve ['Paso 4 completado']  → logs = [..., 'Paso 4 completado']   (MEJORA 3)
create_summary       →  devuelve ['Paso 5 completado']  → logs = [..., 'Paso 5 completado']   (MEJORA 3)
```

En el original, `generate_minutes` y `create_summary` no escribían en `logs` y el historial acababa con tres mensajes.

#### Qué pasa si cambias algo ✅

Comprobado con un grafo mínimo de dos nodos que devuelven `["Paso 1"]` y `["Paso 2"]`:

| Variante | Resultado final de `logs` |
|---|---|
| `logs: Annotated[list[str], add]` (como el script) | `['Paso 1', 'Paso 2']` |
| `logs: list[str]` (sin reducer) | `['Paso 2']`: cada nodo **sustituye** al anterior |
| Con reducer, pero sin `logs` en el estado inicial | `['Paso 1', 'Paso 2']` |
| Con reducer, y el nodo devuelve `"Paso"` (un `str`, no una lista) | `TypeError: can only concatenate list (not "str") to list` |
| Con reducer y estado inicial `logs: ["inicial"]` (script completo) | `['inicial', 'Paso 1 completado', ...]` |

**Puntos clave**

- El reducer se elige **en el esquema**, no en los nodos. Los nodos solo devuelven su trocito.
- Con `add`, el nodo debe devolver una **lista** (`["Paso 1 completado"]`), aunque tenga un solo elemento.

---

### Lección 4 — Trocear las respuestas del modelo (MEJORA 5)

**Objetivo:** convertir el texto del modelo en una lista limpia, aunque no respete del todo el formato.

```python
# Parte la respuesta por el separador y por saltos de línea; quita viñetas y líneas de título ("...:").
def dividir_respuesta(texto: str, separador: str) -> list[str]:
    elementos = []
    for linea in texto.splitlines():
        for parte in linea.split(separador):
            parte = parte.strip().lstrip("-•*").strip()
            if parte and not parte.endswith(":"):
                elementos.append(parte)
    return elementos
```

| Código | Qué hace y por qué |
|---|---|
| `texto.splitlines()` | Recorre la respuesta línea a línea. |
| `linea.split(separador)` | Parte cada línea por el separador pedido (`,`, `;` o `\|`). |
| `.strip().lstrip("-•*").strip()` | Quita espacios y viñetas iniciales. |
| `if parte and not parte.endswith(":")` | Descarta lo vacío y las líneas de título como `Participantes:`. |

El original hacía `response.content.split(',')`: con una lista en varias líneas, todo quedaba en **un** elemento. Comprobado ✅:

| Respuesta del modelo | Original (`split`) | `dividir_respuesta` |
|---|---|---|
| `Ana, Luis` | 2 elementos | 2 elementos |
| `Participantes:` + `- Ana Pérez` + `- Luis Gil` (en líneas) | 1 elemento (todo junto) | `['Ana Pérez', 'Luis Gil']` |
| `Ana hace X` + `Luis hace Y` (en líneas, con separador `\|`) | 1 elemento | 2 elementos |

**Ojo:** sigue dependiendo de que el modelo use separadores. La solución completa sería la salida estructurada (`with_structured_output`), que no se aplica porque cambiaría la estructura del script (ver *Explicación*).

---

### Lección 5 — Los nodos

**Objetivo:** ver cómo cada nodo devuelve su actualización parcial y su mensaje de `logs`.

Los tres extractores siguen el mismo patrón. Este es el primero:

```python
# Cada nodo devuelve solo las claves que cambia (-> dict); 'logs' se acumula gracias al reducer.
def extract_participants(state: State) -> dict:
    """Extrae los participantes de la reunión."""
    prompt = f"""
    De las siguientes notas de reunión, extrae SOLO los nombres de los participantes.
    
    Notas: {state['notes']}
    
    Responde ÚNICAMENTE con una lista de nombres separados por comas, sin explicaciones adicionales.
    Ejemplo: Juan García, María López, Carlos Ruiz
    """
    
    response = llm.invoke(prompt)
    participants = dividir_respuesta(response.content, ',')
    
    print(f"✓ Participantes extraídos: {len(participants)} personas")
    
    return {
        'participants': participants,
        'logs': ["Paso 1 completado"]
    }
```

| Código | Qué hace y por qué |
|---|---|
| `-> dict` | **MEJORA 2.** El original decía `-> State`, pero el nodo devuelve solo dos claves. La documentación oficial muestra nodos que devuelven diccionarios parciales. |
| `prompt = f"""..."""` | Construye el texto para el modelo e inserta las notas con `{state['notes']}`. |
| `llm.invoke(prompt)` | Llama al modelo. El script lee el texto con `response.content` 📘. |
| `dividir_respuesta(..., ',')` | **MEJORA 5** (Lección 4). |
| `return {...}` | Actualización parcial: una clave **sin** reducer (se sustituye) y `logs` (se acumula). |

Los cinco nodos:

| Nodo | Separador | Devuelve | Mejoras |
|---|---|---|---|
| `extract_participants` | `,` | `participants`, `logs` | 2, 5 |
| `identify_topics` | `;` | `topics` (máx. `MAX_TEMAS`), `logs` | 2, 5, 7 |
| `extract_actions` | `\|` | `action_items`, `logs` | 2, 5, 6 |
| `generate_minutes` | — | `minutes`, `logs` | 2, 3, 7 |
| `create_summary` | — | `summary`, `logs` | 2, 3, 7, 8 |

**`identify_topics` (MEJORA 7).** El prompt pide 3-5 temas; ahora se recortan a 5 con `[:MAX_TEMAS]`, que toma los primeros elementos de la lista. Con 7 temas en la respuesta quedan 5 ✅.

```python
    # Como mucho MAX_TEMAS temas, aunque el modelo devuelva más.
    topics = dividir_respuesta(response.content, ';')[:MAX_TEMAS]
```

**`extract_actions` (MEJORA 6).** Dos correcciones:

```python
    Formato de respuesta: todas las acciones en una sola línea, separadas por |
```

```python
    response = llm.invoke(prompt)
    respuesta = response.content.strip()
    
    # Solo cuenta como "sin acciones" si la respuesta ES esa frase (sin mayúsculas, comillas ni punto final).
    if respuesta.strip('"').rstrip(".").lower() == "no se identificaron acciones específicas":
        action_items = []
    else:
        action_items = dividir_respuesta(respuesta, '|')
```

- 🔀 El prompt original decía *"Una acción por línea, separadas por |"*, una instrucción contradictoria. Ahora pide una sola línea con `|`. Aun así, `dividir_respuesta` también parte por saltos de línea.
- El original comprobaba `"No se identificaron" in response.content`: distinguía mayúsculas y bastaba con que la frase apareciera **en cualquier parte**. Una acción como *"No se identificaron riesgos, Luis lo confirma"* hacía perder **todas** las acciones. Ahora la respuesta debe ser exactamente la frase acordada. Comprobado ✅:
  - `"No se identificaron acciones específicas."`, con comillas y punto, da 0 acciones.
  - `Ana revisa el presupuesto | No se identificaron riesgos, Luis lo confirma` da 2 acciones.

**`generate_minutes` y `create_summary` (MEJORAS 3, 7 y 8).** Escriben `"Paso 4 completado"` y `"Paso 5 completado"` en `logs`, y avisan si el texto supera el límite de palabras (sin recortarlo):

```python
    response = llm.invoke(prompt)
    palabras = len(response.content.split())
    
    print(f"✓ Minuta generada: {palabras} palabras")
    # Se avisa (no se recorta) si el modelo no respeta el límite del prompt.
    if palabras > MAX_PALABRAS_MINUTA:
        print(f"⚠️ La minuta supera las {MAX_PALABRAS_MINUTA} palabras pedidas")
    
    return {
        'minutes': response.content,
        'logs': ["Paso 4 completado"]
    }
```

Con una minuta simulada de 160 palabras y un resumen de 35 aparecen los dos avisos ✅. **MEJORA 8:** `print("✓ Resumen creado")` y los títulos de `display_results` ya no llevan la `f` de f-string, porque no tienen variables.

`create_summary` no recibe la minuta: solo los tres primeros participantes, el primer tema y el **número** de acciones (ver el archivo completo).

---

### Lección 6 — El grafo

**Objetivo:** conectar los cinco nodos en secuencia. Sin cambios respecto al original.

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

### Lección 7 — Transcripción con Whisper (MEJORA 9)

**Objetivo:** convertir audio o vídeo en texto antes de entrar al grafo, sin procesar los errores como si fueran notas.

```python
# Devuelve el texto transcrito, o None si falla (así el error no se procesa como notas).
def transcribe_media_direct(file_path: str) -> str | None:
```

```python
    except Exception as e:
        print(f"❌ Error en transcripción: {e}")
        return None
```

- **Esta parte sigue en OpenAI** aunque el chat sea DeepSeek (ver *Explicación*). Necesita `OPENAI_API_KEY`.
- **MEJORA 9.** El original devolvía el texto `"Error: ..."`, y el programa lo procesaba como si fueran las notas: el modelo inventaba participantes y una minuta a partir del mensaje de error. Ahora devuelve `None` (anotado como `-> str | None`) y el programa principal se detiene (Lección 9).
- ⚠️ Los parámetros de `client.audio.transcriptions.create` (`model="whisper-1"`, `language`, `prompt`, `response_format`) son de la API de OpenAI, no de LangChain, y no se han contrastado con las fuentes permitidas.

---

### Lección 8 — Procesar y mostrar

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
    # Historial acumulado por el reducer: un mensaje por cada uno de los cinco nodos.
    print(result['logs'])
```

Salida de esa línea con el modelo simulado ✅:

```text
['Paso 1 completado', 'Paso 2 completado', 'Paso 3 completado', 'Paso 4 completado', 'Paso 5 completado']
```

---

### Lección 9 — El programa principal (MEJORAS 9 a 12)

**Objetivo:** elegir el archivo, comprobar que se puede procesar y lanzar todo.

```text
compilar grafo → diálogo de archivo ─┬─ sin entorno gráfico (TclError) → ❌ y SystemExit(1)    (MEJORA 12)
                                     ├─ cancelado                       → SystemExit(0)
                                     ├─ audio/vídeo ─┬─ sin OPENAI_API_KEY      → ❌ y SystemExit(1)  (MEJORA 10)
                                     │               ├─ transcripción falla     → ❌ y SystemExit(1)  (MEJORA 9)
                                     │               └─ texto transcrito
                                     └─ otro archivo → leer como texto UTF-8
               → ¿texto vacío? → ❌ y SystemExit(1)                                             (MEJORA 11)
               → process_meeting_notes → display_results
```

```python
    # Pequeña interfaz gráfica: selector de archivo
    # Sin entorno gráfico, tkinter lanza TclError: se avisa y se termina.
    try:
        Tk().withdraw()
        file_path = filedialog.askopenfilename(
            title="Selecciona un vídeo o transcripción",
            filetypes=[
                ("Vídeo/Audio", "*.mp4 *.mov *.m4a *.mp3 *.wav *.mkv *.webm"),
                ("Texto", "*.txt *.md")
            ]
        )
    except TclError:
        print("❌ No hay entorno gráfico para abrir el selector de archivos.")
        raise SystemExit(1)
```

```python
    if ext in media_exts:
        # Whisper necesita la clave de OpenAI: se comprueba antes de intentarlo.
        if not os.environ.get("OPENAI_API_KEY"):
            print("❌ Falta OPENAI_API_KEY en el .env: hace falta para transcribir audio o vídeo.")
            raise SystemExit(1)
        notes = transcribe_media_direct(file_path)
        if notes is None:
            print("❌ No se pudo transcribir el archivo; no se generan resultados.")
            raise SystemExit(1)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            notes = f.read()

    # Sin texto no se llama al modelo.
    if not notes.strip():
        print("❌ El archivo no contiene texto que procesar.")
        raise SystemExit(1)
```

Cada rama del diagrama se ha comprobado ✅ con el diálogo, OpenAI y el modelo simulados:

| Caso | Mensaje | Código de salida |
|---|---|---|
| Sin entorno gráfico | `❌ No hay entorno gráfico para abrir el selector de archivos.` | 1 |
| Diálogo cancelado | `No se seleccionó archivo.` | 0 |
| `.mp3` sin `OPENAI_API_KEY` | `❌ Falta OPENAI_API_KEY en el .env: ...` | 1 |
| Falla la transcripción | `❌ Error en transcripción: ...` y `❌ No se pudo transcribir el archivo; ...` | 1 |
| Archivo de texto vacío | `❌ El archivo no contiene texto que procesar.` | 1 |
| Sin `DEEPSEEK_API_KEY` | `❌ Falta DEEPSEEK_API_KEY en el archivo .env de la raíz del curso.` | 1 (al arrancar) |
| Archivo de texto con notas | Resultados completos y `logs` con 5 pasos | 0 |

- `notes.strip()` quita espacios y saltos de línea: si no queda nada, el archivo estaba vacío.
- Todo va dentro de `if __name__ == "__main__":`, así que no se ejecuta si importas el módulo.

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo acumulo valores en una clave del estado?

Pega un reducer a la clave con `Annotated` y devuelve **listas** desde los nodos. Fragmento en la **forma oficial** (la documentación importa `Annotated` por separado; el script lo importa en la misma línea que `TypedDict`):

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

Sustituye `llm` por un objeto con un método `invoke` que devuelva respuestas fijas. Este código **no forma parte del script**: es un script de prueba aparte que se lanza desde la raíz del curso:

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

Al cargar el módulo se crea el `ChatDeepSeek` real (sin llamarlo), así que `DEEPSEEK_API_KEY` debe estar en el `.env`. Salida ✅: la lista de los cinco pasos.

### ¿Cómo vuelvo a usar OpenAI?

Descomenta las dos líneas de `ChatOpenAI` y comenta las de `ChatDeepSeek`. Cambia también la comprobación de la clave (Lección 2) para que mire `OPENAI_API_KEY`. En la versión limpia quedaría así:

```text
from langchain_openai import ChatOpenAI
# from langchain_deepseek import ChatDeepSeek
...
if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit("❌ Falta OPENAI_API_KEY en el archivo .env de la raíz del curso.")
...
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
# llm = ChatDeepSeek(model="deepseek-chat", temperature=0.3)
```

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `❌ Falta DEEPSEEK_API_KEY ...` al arrancar ✅ | No está la clave en el `.env`. | Añádela al `.env` de la raíz. |
| `ModuleNotFoundError: No module named 'langchain_deepseek'` | Falta el paquete. | `pip install -r requirements.txt` (ya incluye `langchain-deepseek`). |
| `❌ Falta OPENAI_API_KEY ...` con un audio ✅ | Whisper sigue usando OpenAI. | Añade `OPENAI_API_KEY`, o usa un archivo de texto. |
| `❌ No se pudo transcribir el archivo` ✅ | La API de OpenAI devolvió un error (se muestra encima). | Revisa el mensaje `❌ Error en transcripción: ...`. |
| `❌ No hay entorno gráfico ...` ✅ | `tkinter` no puede abrir ventanas. | Ejecuta en un equipo con escritorio, o prueba el grafo sin diálogo (receta anterior). |
| `⚠️ La minuta supera las 150 palabras pedidas` ✅ | El modelo no respetó el límite del prompt. | Es un aviso; el texto se conserva completo. |
| `logs` solo tiene el último mensaje ✅ | La clave se declaró sin reducer (`list[str]`). | Declárala como `Annotated[list[str], add]`. |
| `TypeError: can only concatenate list (not "str") to list` ✅ | Un nodo devolvió `logs` como texto. | Devuelve `["mensaje"]`. |
| La clave no se carga al probar con `python -c` ✅ | En modo interactivo, `load_dotenv()` busca el `.env` desde la carpeta actual. | Prueba desde un script, o lanza desde la raíz del curso. |

---

## Referencia

### Importaciones

| Importación | Paquete | Uso en el script |
|---|---|---|
| `StateGraph, START, END` | `langgraph` | Grafo y nodos virtuales |
| `ChatDeepSeek` | `langchain-deepseek` | Modelo compartido por los nodos (MEJORA 1) |
| `ChatOpenAI` | `langchain-openai` | **Comentado**; era el modelo del original |
| `TypedDict, Annotated` | `typing` (estándar) | Esquema del estado y reducer |
| `add` | `operator` (estándar) | Reducer de `logs` |
| `Tk, filedialog, TclError` | `tkinter` (estándar) | Diálogo de archivo y su error |
| `openai` | `openai` | Transcripción con Whisper |
| `os` | estándar | Extensión del archivo y claves |
| `load_dotenv` | `python-dotenv` | Carga de claves |

### Claves del estado

| Clave | Tipo | Reducer | Quién la escribe |
|---|---|---|---|
| `notes` | `str` | por defecto (sustituye) | estado inicial |
| `participants` | `list[str]` | por defecto | `extract_participants` |
| `topics` | `list[str]` | por defecto | `identify_topics` |
| `action_items` | `list[str]` | por defecto | `extract_actions` |
| `minutes` | `str` | por defecto | `generate_minutes` |
| `summary` | `str` | por defecto | `create_summary` |
| `logs` | `Annotated[list[str], add]` | `operator.add` (concatena) | estado inicial + los cinco nodos |

### Constantes (MEJORA 7)

| Constante | Valor | Uso |
|---|---|---|
| `MAX_TEMAS` | `5` | Recorta la lista de temas. |
| `MAX_PALABRAS_MINUTA` | `150` | Aviso si la minuta es más larga. |
| `MAX_PALABRAS_RESUMEN` | `30` | Aviso si el resumen es más largo. |

### Reducers mencionados en la documentación oficial

| Reducer | Qué hace | ¿Lo usa el script? |
|---|---|---|
| Por defecto | Sustituye el valor anterior por el nuevo. | Sí (seis claves) |
| `operator.add` | Concatena listas. | Sí (`logs`) |
| Función propia `f(left, right)` | Lo que tú programes; por ejemplo, `left + right`. | No |
| `add_messages` | Para claves de mensajes; la documentación indica que `operator.add` *"only appends"* y no puede actualizar un mensaje existente. | No |
| `Overwrite` | Salta el reducer y sustituye el valor (por ejemplo, para vaciarlo). | No |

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
| `OPENAI_API_KEY` | Transcripción con Whisper | Solo para archivos de audio o vídeo ✅ |

### Códigos de salida

| Código | Cuándo |
|---|---|
| `0` | Fin normal o diálogo cancelado. |
| `1` | Falta una clave, no hay entorno gráfico, falla la transcripción o el texto está vacío. |

---

## Explicación

### ¿Por qué hace falta un reducer para el historial?

Porque, sin reducer, cada actualización **sustituye** el valor. Si cinco nodos devuelven `logs`, solo sobrevive el último ✅. El reducer `add` cambia esa regla para una sola clave: la nueva lista se **suma** a la que había.

### ¿Por qué el reducer va en el esquema y no en cada nodo?

Porque así los nodos no necesitan saber qué hay ya en `logs`: devuelven solo su mensaje y LangGraph aplica la regla. La documentación oficial lo describe así: los nodos devuelven actualizaciones parciales y LangGraph las aplica a través del reducer de cada clave.

### ¿Por qué `Annotated`?

`Annotated[T, x]` es la forma estándar de Python de añadir un dato extra a un tipo sin cambiar el tipo. El tipo de `logs` sigue siendo `list[str]`; el dato extra (`add`) es lo que LangGraph lee como reducer. Es la sintaxis que usa la documentación oficial.

### ¿Por qué la transcripción sigue en OpenAI?

Porque la página oficial de `ChatDeepSeek` marca *Audio input* como no soportado y no menciona transcripción. Sin un sustituto, quitar `openai` rompería la opción de procesar audio o vídeo. Por eso solo se ha cambiado el **modelo de chat**, que es lo que usan los cinco nodos.

### ¿Por qué avisar y no recortar la minuta y el resumen?

Porque cortar un texto formal a mitad de frase lo estropearía. Con los temas, en cambio, quitar los sobrantes no rompe nada.

### ¿Por qué devolver `None` en vez del texto del error?

Porque el texto del error no es una reunión. Si se procesa, el modelo genera resultados inventados que parecen válidos. Con `None`, el programa sabe que no hay notas y se detiene con un mensaje claro.

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Que cada nodo reemplace el valor | Clave sin reducer (`notes: str`) |
| Acumular una lista (historial, resultados) | `Annotated[list[...], add]` |
| Acumular mensajes de chat | `add_messages` (documentación oficial) |
| Una regla de mezcla propia | Una función `f(left, right)` dentro de `Annotated` |
| Reemplazar una clave que tiene reducer | `Overwrite` (documentación oficial) |
| Que la respuesta del modelo tenga siempre el formato esperado | Salida estructurada (no cubierta aquí) |

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| — | El original no cargaba el `.env` y fallaba al arrancar sin la clave en el sistema ✅. | `from dotenv import load_dotenv` y `load_dotenv()` (regla de claves). | Imports, Lección 2 |
| 1 | Se pidió usar DeepSeek en lugar de OpenAI. | `ChatOpenAI` comentado; `ChatDeepSeek(model="deepseek-chat", temperature=0.3)`. Whisper sigue en OpenAI. | Imports, Lección 2 |
| 2 | Los nodos se anotaban `-> State`, pero devuelven solo algunas claves. | `-> dict`. | Los cinco nodos |
| 3 | Los pasos 4 y 5 no quedaban en el historial. | `generate_minutes` y `create_summary` escriben en `logs`. | Lección 5 |
| 4 | Convivían `List[str]` y `list[str]`. | Solo `list[str]`; se quita `List` del import. | Lección 3 |
| 5 | `split()` por un solo separador fallaba con listas en varias líneas o con viñetas. | Función `dividir_respuesta`. | Lección 4 |
| 6 | Prompt contradictorio y detección frágil de "no hay acciones". | Prompt con una sola línea; comparación exacta y sin mayúsculas. | `extract_actions` |
| 7 | Los límites de los prompts no se comprobaban. | Máximo 5 temas; avisos de 150 y 30 palabras. | Lecciones 2 y 5 |
| 8 | `print(f"...")` sin variables. | Sin `f`. | `create_summary`, `display_results` |
| 9 | El texto del error de transcripción se procesaba como notas. | `None` y parada del programa. | Lecciones 7 y 9 |
| 10 | Faltaba una clave → error largo, o error tardío en la transcripción. | Comprobación de `DEEPSEEK_API_KEY` al arrancar y de `OPENAI_API_KEY` antes de transcribir. | Lecciones 2 y 9 |
| 11 | Con un archivo vacío se llamaba al modelo igualmente. | Se avisa y se para. | Lección 9 |
| 12 | Sin entorno gráfico, traza de `TclError`. | Mensaje claro. | Lección 9 |

Todo lo demás (prompts de los nodos salvo el de acciones, reducer, grafo, `process_meeting_notes`) es igual que en el original. El AST de la versión comentada es idéntico al de la limpia ✅.

### Lo que este documento no cubre

- `add_messages`, `MessagesState`, `Overwrite` y los reducers propios: solo se mencionan.
- La salida estructurada (`with_structured_output`) y la ejecución en paralelo de los extractores: quedan como sugerencias no aplicadas en la versión comentada.
- La API de transcripción de OpenAI (Whisper) y `tkinter`: quedan fuera de las fuentes permitidas.
- Los demás archivos del tema.

### Observaciones sobre el archivo

- **Rutas:** el script no contiene rutas absolutas ni rutas a archivos del proyecto; no hacía falta `RAIZ`.
- **Proveedor:** las versiones generadas usan DeepSeek para el chat y OpenAI para el audio, así que pueden necesitar las dos claves.
- ⚠️ Las respuestas de `deepseek-chat` pueden diferir de las de `gpt-4o-mini` en formato y longitud. Las mejoras 5 y 6 reducen el riesgo, pero no se ha probado con el modelo real.
- Los defectos detectados en el original (anotación `-> State`, historial incompleto, prompt contradictorio, detección frágil, límites sin comprobar, error de transcripción procesado como notas) están corregidos en las versiones generadas (ver la tabla anterior). Las sugerencias que no se aplican están al final de la versión comentada.

---

## Autoevaluación

1. ¿Qué devuelve un nodo de LangGraph: el estado completo o una actualización parcial?
2. ¿Qué hace el reducer por defecto con una clave?
3. ¿Qué significa `Annotated[list[str], add]` en el `State`?
4. Si `logs` vale `["Paso 1 completado"]` y un nodo devuelve `{'logs': ["Paso 2 completado"]}`, ¿cuál es el nuevo valor?
5. ¿Qué pasaría con `logs` si se declarara como `list[str]` sin `Annotated`?
6. ¿Por qué el nodo devuelve `["Paso 1 completado"]` y no `"Paso 1 completado"`?
7. ¿Cuántos mensajes tiene `logs` al final en la versión mejorada y cuántos tenía en el original?
8. ¿Qué líneas cambian para usar DeepSeek y por qué la transcripción sigue en OpenAI?
9. ¿Qué problema resuelve `dividir_respuesta` frente a `split(',')`?
10. ¿Por qué `transcribe_media_direct` devuelve `None` cuando falla?

### Respuestas

1. Una actualización parcial: solo las claves que cambia.
2. Sustituye el valor anterior por el nuevo.
3. Que `logs` es una lista de textos cuyo reducer es `operator.add`: las actualizaciones se concatenan.
4. `["Paso 1 completado", "Paso 2 completado"]`.
5. Cada nodo sustituiría la lista y al final solo quedaría el último mensaje.
6. Porque `add` concatena listas; con un `str` LangGraph lanza `TypeError` ✅.
7. Cinco en la versión mejorada (MEJORA 3); tres en el original.
8. El import (`ChatDeepSeek` en lugar de `ChatOpenAI`) y la creación de `llm`. La transcripción sigue en OpenAI porque `ChatDeepSeek` no admite entrada de audio.
9. Si el modelo responde con una lista en varias líneas o con viñetas, `split(',')` lo deja todo en un elemento; `dividir_respuesta` parte también por líneas y quita viñetas y títulos.
10. Para que el texto del error no se procese como si fueran las notas; el programa principal ve `None` y se detiene.

---

## Resumen

| Concepto | En una línea |
|---|---|
| Estado | Diccionario declarado con `TypedDict` que recorre el grafo. |
| Actualización parcial | Cada nodo devuelve solo las claves que cambia (`-> dict`). |
| Reducer | Función `(actual, nuevo) → resultado` que decide cómo se mezcla cada clave. |
| Reducer por defecto | Sustituye. |
| `Annotated[list[str], add]` | Pega `operator.add` a la clave: las listas se concatenan. |
| `logs` | Historial de los cinco pasos acumulado por el reducer. |
| `ChatDeepSeek` | Modelo de chat de DeepSeek; sustituye a `ChatOpenAI` cambiando dos líneas. |
| `dividir_respuesta` | Trocea las respuestas del modelo de forma tolerante. |
| Errores claros | Claves, transcripción, archivo vacío y entorno gráfico se comprueban con mensajes concretos. |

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
