# 4.2 Procesador de reuniones con LangGraph

> **Cómo usar este texto.** Léelo con el script abierto al lado. El *Tutorial* recorre el código bloque a bloque; la *Guía práctica* y la *Referencia* sirven para consultar; la *Explicación* responde a los "¿por qué?" y resume los cambios respecto al original.
>
> **Procede de:** `Tema4/procesador_reuniones_langgraph.py` (original, sin numerar; orden de estudio asignado: 4.2). Versiones generadas: `Tema4/4.2_procesador_reuniones_langgraph.py` (comentada) y `Tema4/4.2_procesador_reuniones_langgraph_limpio.py` (limpia). Por indicación expresa, se ha usado como contexto la especificación del proyecto `Tema4/Sistema_de_Procesamiento_de_Reuniones_con_IA_y_LangGraph.md` (en adelante, *la especificación*).
>
> **Versión mejorada.** A petición del usuario, las versiones generadas **no son idénticas al original**: incorporan 12 mejoras (`MEJORA 1` a `MEJORA 12` en la versión comentada). El Tutorial explica el código mejorado e indica en cada lección qué cambia; la tabla completa está en *Explicación → Cambios respecto al original*.
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del script o de la especificación y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, el archivo se contradice a sí mismo o el script difiere de la especificación.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con langgraph 1.2.24, langchain-core 1.8.4, langchain-openai 1.8.5, openai 3.59.0, python-dotenv 1.2.4 y Python 3.14.4.
>
> **Sobre las ejecuciones.** La versión mejorada se ha ejecutado **una vez contra el modelo real** (`gpt-4o-mini`) con unas notas de prueba inventadas, llamando a las funciones directamente para no depender del diálogo de archivos. Las mejoras se han comprobado una a una con un modelo simulado que devuelve respuestas fijas. La transcripción con Whisper **no** se ha ejecutado contra la API.

---

## Antes de empezar

### Qué vas a aprender

- Cómo se aplica el patrón de 4.1 (estado, nodos, aristas, compilar, invocar) a un caso real con un **modelo de lenguaje** dentro de cada nodo.
- Cómo dividir un problema en **nodos especializados** que se pasan información a través del estado.
- Cómo convertir la respuesta de texto del modelo en listas de Python, y cómo hacerlo de forma robusta.
- Cómo cargar las claves desde `.env` y cómo transcribir audio con Whisper.
- Cómo detectar y corregir los puntos débiles de un programa con LLM.

### Qué necesitas

- Haber estudiado `ESTUDIO_4.1_primer_programa_langgraph.md`.
- Los paquetes `langgraph`, `langchain-openai`, `openai` y `python-dotenv`.
- La clave `OPENAI_API_KEY` en el archivo `.env` de la raíz del curso.
- Un entorno gráfico para el selector de archivos (tkinter).
- Un archivo de prueba: notas `.txt`/`.md` o una grabación. En `Tema4/Recursos/` hay un vídeo de ejemplo, `Simulacion_reunion.mp4` (no se ha abierto para este documento).

### Mapa del tema

```text
archivo ──► (audio/vídeo → Whisper) ──► notes ──► grafo de 5 nodos ──► estado final ──► pantalla
            (texto → leer)

grafo:  START → extract_participants → identify_topics → extract_actions
              → generate_minutes → create_summary → END
```

### Glosario

| Término | Definición |
|---|---|
| **Modelo de chat** | Modelo de lenguaje que recibe mensajes y responde con un mensaje. |
| **`ChatOpenAI`** | Clase de `langchain-openai` que da acceso a los modelos de chat de OpenAI con la interfaz común de LangChain. |
| **Temperatura** | Parámetro de muestreo. Valores bajos dan respuestas más deterministas; altos, más creativas. |
| **`AIMessage`** | Mensaje que devuelve el modelo al llamar a `invoke()`. Su texto se obtiene con `.text` (siempre texto) o `.content` (texto o lista de bloques). |
| **`load_dotenv()`** | Función de `python-dotenv` que carga las variables del archivo `.env` como variables de entorno. |
| **Prompt** | Texto de instrucciones que se envía al modelo. |
| **f-string** | Texto de Python con `f` delante donde `{expresión}` se sustituye por su valor. |
| **Nodo especializado** | Nodo que resuelve una sola subtarea (aquí, una extracción o una redacción). |
| **Actualización parcial** | Diccionario que devuelve un nodo con solo las claves que cambia (ver 4.1). |
| **Whisper** | Modelo de OpenAI para transcribir audio a texto. Aquí se usa con el nombre `whisper-1`. |
| **SDK de OpenAI** | Paquete `openai`, la biblioteca oficial de OpenAI para Python (no forma parte de LangChain). |
| **tkinter** | Biblioteca estándar de Python para interfaces gráficas; aquí solo se usa su diálogo de abrir archivo. |
| **Minuta** | Acta formal de una reunión: asistentes, temas, acuerdos. |

---

## Tutorial

### Preparación

```bash
pip install langgraph langchain-openai openai python-dotenv
python Tema4/4.2_procesador_reuniones_langgraph.py
```

Se abre un diálogo para elegir un archivo. Si cancelas, el programa imprime `No se seleccionó archivo.` y termina.

El script no tiene rutas absolutas: el usuario elige el archivo en el diálogo, así que no necesita `RAIZ`.

### Lección 1 — Importaciones

```python
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, List
import os
from tkinter import Tk, filedialog, TclError
import openai
from dotenv import load_dotenv
```

| Código | Qué hace y por qué |
|---|---|
| `StateGraph, START, END` | Las piezas del grafo (ver 4.1). |
| `ChatOpenAI` | Modelo de chat de OpenAI con la interfaz de LangChain (paquete `langchain-openai`). |
| `TypedDict, List` | Esquema del estado; `List[str]` es "lista de textos". |
| `os` | Solo se usa `os.path.splitext` para obtener la extensión del archivo. |
| `Tk, filedialog, TclError` | Diálogo gráfico para elegir el archivo y el error de tkinter si no puede abrir ventanas. *Cambio:* `TclError` es nuevo (MEJORA 9). |
| `openai` | SDK oficial de OpenAI, usado directamente para la transcripción. |
| `load_dotenv` | Carga las claves desde `.env`. *Cambio:* nuevo (MEJORA 1). |

**Puntos clave:** el script mezcla LangChain (para el modelo de chat) y el SDK de OpenAI sin LangChain (para Whisper). Esa elección es del curso 📘; la especificación la pide así ("`import openai  # Para transcripción Whisper`").

### Lección 2 — Claves y modelo de lenguaje

```python
load_dotenv()

# Configuración
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
```

| Código | Qué hace y por qué |
|---|---|
| `load_dotenv()` | Lee el `.env` y carga `OPENAI_API_KEY` en el entorno. Busca el archivo empezando por la carpeta del script y subiendo, así que encuentra el de la raíz del curso ✅. No sobrescribe variables ya definidas en el sistema. |
| `model="gpt-4o-mini"` | Nombre del modelo de OpenAI. |
| `temperature=0.3` | Temperatura baja: respuestas más deterministas, adecuado para extraer datos. |
| `llm` | Un único modelo que comparten los cinco nodos. |

**Puntos clave:**
- Según la referencia de `ChatOpenAI`, si no se pasa `api_key`, la clave "se leerá de la variable de entorno `OPENAI_API_KEY`". Por eso `load_dotenv()` tiene que ir **antes** de crear `llm`.
- *Cambio (MEJORA 1):* 🔀 el original no llamaba a `load_dotenv()`. Si se lanzaba desde la terminal sin la variable definida, fallaba en la línea de `ChatOpenAI` con `OpenAIError: Missing credentials...` ✅. La versión mejorada carga la clave sola ✅.

### Lección 3 — El estado

```python
# Definición del Estado
class State(TypedDict):
    notes: str
    participants: List[str]
    topics: List[str]
    action_items: List[str]
    minutes: str
    summary: str
```

| Clave | Tipo | La escribe | La leen |
|---|---|---|---|
| `notes` | `str` | `process_meeting_notes` (estado inicial) | Los nodos 1, 2, 3 y 4 |
| `participants` | `List[str]` | `extract_participants` | `generate_minutes`, `create_summary` |
| `topics` | `List[str]` | `identify_topics` | `generate_minutes`, `create_summary` |
| `action_items` | `List[str]` | `extract_actions` | `generate_minutes`, `create_summary` |
| `minutes` | `str` | `generate_minutes` | `create_summary` (nuevo, MEJORA 8) |
| `summary` | `str` | `create_summary` | — (resultado) |

**Puntos clave:** el esquema coincide con el de la especificación 📘.

### Lección 4 — El patrón de los nodos extractores

Los tres primeros nodos siguen el mismo esquema. Este es el primero:

```python
def extract_participants(state: State) -> dict:
    """Extrae los participantes de la reunión."""
    prompt = f"""
    De las siguientes notas de reunión, extrae SOLO los nombres de los participantes.
    
    Notas: {state['notes']}
    
    Responde ÚNICAMENTE con una lista de nombres separados por comas, sin explicaciones adicionales.
    Ejemplo: Juan García, María López, Carlos Ruiz
    """
    
    response = llm.invoke(prompt)
    participants = [p.strip() for p in response.text.split(',') if p.strip()]
    
    print(f"✓ Participantes extraídos: {len(participants)} personas")
    
    return {
        'participants': participants
    }
```

```text
state['notes'] ──► prompt ──► llm.invoke ──► "Ana García, Luis Pérez" ──► split(',') + strip ──► ['Ana García', 'Luis Pérez']
```

| Código | Qué hace y por qué |
|---|---|
| `-> dict` | El nodo devuelve una actualización parcial. *Cambio (MEJORA 2):* el original anotaba `-> State`, que no corresponde a lo que devuelve; la documentación oficial dice que los nodos "devuelven actualizaciones parciales, no el estado completo". |
| `prompt = f"""..."""` | Instrucciones con las notas insertadas, un formato de salida fijo y un ejemplo. |
| `llm.invoke(prompt)` | Envía el texto al modelo. La documentación de modelos indica que `invoke()` acepta un mensaje o una lista de mensajes; un texto simple sirve. Devuelve un `AIMessage`. |
| `response.text` | Texto de la respuesta. *Cambio (MEJORA 3):* el original usaba `.content`. Según la documentación de `ChatOpenAI`, `.text` devuelve siempre el texto como `str`, mientras que `.content` puede ser una lista de bloques en algunos modos (con una lista de bloques, `.text` los une: comprobado ✅). |
| `split(',')`, `strip()`, `if p.strip()` | Parte por comas, quita espacios y descarta trozos vacíos. Con respuesta vacía, la lista queda vacía ✅. |

Los otros dos nodos cambian el prompt, el separador y el tratamiento:

| Nodo | Pide | Separador | Tratamiento extra |
|---|---|---|---|
| `extract_participants` | Nombres | `,` | — |
| `identify_topics` | 3-5 temas | `;` | Se conservan como mucho 5 (MEJORA 4) ✅ |
| `extract_actions` | Acciones con responsable, en una línea | `\|` (y saltos de línea) | Lista vacía si aparece "no se identificaron", en mayúsculas o minúsculas (MEJORAS 5 y 6) ✅ |

```python
    response = llm.invoke(prompt)
    texto = response.text.replace('\n', '|')
    
    if "no se identificaron" in texto.lower():
        action_items = []
    else:
        action_items = [a.strip() for a in texto.split('|') if a.strip()]
```

**Puntos clave:**
- *Cambio (MEJORA 5):* 🔀 el prompt original se contradecía: "Una acción por línea, separadas por |". Si el modelo respondía con una acción por línea sin `|`, todas quedaban en un único elemento ✅. Ahora el prompt pide "todas las acciones en una sola línea, separadas por |" y, por si acaso, los saltos de línea se convierten en `|` antes de partir (`"Ana revisa\nLuis llama"` → `['Ana revisa', 'Luis llama']` ✅).
- *Cambio (MEJORA 6):* la frase de "sin acciones" se busca con `lower()`, así que `"NO SE IDENTIFICARON..."` también da una lista vacía ✅.
- *Cambio (MEJORA 4):* `topics = topics[:5]` aplica en el código el máximo que el prompt solo pedía. El mínimo de 3 no se fuerza: si la reunión trata menos temas, inventarlos sería peor.
- La técnica de "pedir un formato con separador y partir el texto" sigue dependiendo de que el modelo obedezca. Un nombre escrito como "García, Juan" se partiría en dos.

### Lección 5 — Los nodos redactores

`generate_minutes` reúne los resultados anteriores:

```python
    participants_str = ", ".join(state['participants']) if state['participants'] else "No identificados"
    topics_str = "\n• ".join(state['topics']) if state['topics'] else "No se identificaron temas"
    actions_str = "\n• ".join(state['action_items']) if state['action_items'] else "No se definieron acciones específicas"
```

| Código | Qué hace y por qué |
|---|---|
| `", ".join(...)` | Lista de participantes como texto. |
| `"\n• ".join(...)` | Une los elementos con salto de línea y viñeta; el prompt pone la primera viñeta (`• {topics_str}`). |
| `... if ... else "..."` | Frase fija cuando la lista está vacía. *Cambio (MEJORA 7):* el original solo lo hacía con las acciones; con participantes o temas vacíos dejaba un hueco o una viñeta sin texto ✅. |

El prompt de la minuta (sin cambios) incluye participantes, temas, acciones **y** `NOTAS ORIGINALES`, y pide una minuta de máximo 150 palabras con encabezado, asistentes, puntos y acuerdos. Después:

```python
    palabras = len(minutes.split())
    print(f"✓ Minuta generada: {palabras} palabras")
    if palabras > 150:
        print("⚠️ La minuta supera el límite de 150 palabras")
```

*Cambio (MEJORA 4):* el límite se comprueba y se avisa ✅; no se recorta, para no dejar la minuta a medias. `split()` cuenta palabras de forma aproximada (los símbolos de Markdown como `**` o `-` sueltos cuentan como palabras).

`create_summary` recibe ahora toda la información procesada:

```python
    Participantes: {', '.join(state['participants']) or 'No identificados'}
    Temas: {'; '.join(state['topics']) or 'General'}
    Acciones acordadas: {' | '.join(state['action_items']) or 'Ninguna'}
    Minuta: {state['minutes']}
```

| Expresión | Valor |
|---|---|
| `', '.join(...) or 'No identificados'` | Todos los participantes; si la lista está vacía, `join` da `""` y `or` pone la frase fija. |
| `'; '.join(state['topics']) or 'General'` | Todos los temas, o `General`. |
| `' \| '.join(state['action_items']) or 'Ninguna'` | El texto de las acciones, no solo su número. |
| `state['minutes']` | La minuta generada en el nodo anterior. |

**Puntos clave:**
- *Cambio (MEJORA 8):* 🔀 la especificación dice que el resumen toma como entrada "Toda la información procesada", pero el original solo pasaba 3 participantes, el primer tema y el **número** de acciones. Ahora el prompt incluye la minuta y las acciones ✅.
- *Cambio (MEJORAS 4 y 10):* imprime el número de palabras y avisa si pasa de 30 ✅. El original imprimía `print(f"✓ Resumen creado")`, un f-string sin variables.

### Lección 6 — El grafo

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
| `add_node(nombre, función)` | Cinco nodos; cada nombre coincide con el de su función. |
| `add_edge(...)` ×6 | Cadena fija de `START` a `END`, en el orden de la especificación. |
| `return workflow.compile()` | Devuelve el grafo ejecutable. |

**Puntos clave:** sin cambios respecto al original. El orden importa: `generate_minutes` necesita lo que escriben los tres primeros nodos, y `create_summary` usa además la minuta.

### Lección 7 — Transcripción con Whisper

```python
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

| Código | Qué hace y por qué |
|---|---|
| `openai.OpenAI()` | Cliente del SDK de OpenAI; toma la clave del entorno (lo dice el comentario original 📘), que `load_dotenv()` ya ha cargado. |
| `open(file_path, "rb")` | Abre el archivo en binario para enviarlo. |
| `model="whisper-1"`, `language="es"`, `prompt=...` | Modelo, idioma y texto de contexto para la transcripción 📘. |
| `response_format="text"` | En el SDK instalado, la sobrecarga de `create` para `"text"` está declarada con retorno `str` (comprobado leyendo el código del SDK). Por eso se le puede aplicar `len(transcript)`. |

Si algo falla:

```python
    except Exception as e:
        print(f"❌ Error en transcripción: {e}")
        raise RuntimeError(f"No se pudo transcribir el archivo: {e}") from e
```

**Puntos clave:**
- *Cambio (MEJORA 11):* 🔀 el original devolvía el texto `"Error: ..."` y ese texto se procesaba como si fueran las notas de la reunión ✅. Ahora lanza un `RuntimeError`; `from e` conserva la causa original (por ejemplo, `FileNotFoundError` con un archivo inexistente ✅), y el bloque principal detiene el programa.
- Los parámetros de Whisper pertenecen a la API de OpenAI, no a LangChain, y no se han contrastado con su documentación ⚠️.

### Lección 8 — Procesar y mostrar

```python
def process_meeting_notes(notes: str, app):
    """Procesa una nota de reunión individual."""
    initial_state = {
        'notes': notes,
        'participants': [],
        'topics': [],
        'action_items': [],
        'minutes': '',
        'summary': ''
    }
```

| Código | Qué hace y por qué |
|---|---|
| `initial_state` | Notas más las demás claves vacías. Invocar solo con `{"notes": ...}` también funciona ✅, pero así queda claro qué se rellenará. |
| `app.invoke(initial_state)` | Ejecuta los cinco nodos y devuelve el estado final. |
| `display_results(result, 1)` | Imprime participantes, temas, acciones, minuta y resumen con iconos. |

Sin cambios respecto al original.

### Lección 9 — El bloque principal

```python
    try:
        Tk().withdraw()
    except TclError:
        print("❌ No hay entorno gráfico disponible para el selector de archivos.")
        raise SystemExit(1)
```

```python
    if ext in media_exts:
        try:
            notes = transcribe_media_direct(file_path)
        except RuntimeError:
            raise SystemExit(1)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            notes = f.read()

    if not notes.strip():
        print("❌ El archivo no contiene texto que procesar.")
        raise SystemExit(1)
```

| Código | Qué hace y por qué |
|---|---|
| `if __name__ == "__main__":` | El bloque solo se ejecuta al lanzar el archivo, no al importarlo. Gracias a eso se pudo importar el script para las pruebas ✅. |
| `Tk().withdraw()` | Crea la ventana principal de tkinter y la oculta; solo se ve el diálogo. |
| `except TclError` | *Cambio (MEJORA 9):* sin entorno gráfico, muestra un mensaje claro y sale con código 1 ✅, en vez de una traza larga. |
| `filedialog.askopenfilename(...)` | Diálogo con dos filtros: audio/vídeo y texto. Si cancelas, termina sin error. |
| `os.path.splitext(...)[1].lower()` | Extensión en minúsculas (`.MP4` → `.mp4`). |
| `except RuntimeError: raise SystemExit(1)` | *Cambio (MEJORA 11):* si la transcripción falla, el programa se detiene. |
| `errors="ignore"` | Descarta caracteres no decodificables en vez de fallar. |
| `if not notes.strip()` | *Cambio (MEJORA 12):* con un archivo vacío no se invoca el grafo, así no se gastan cinco llamadas al modelo. |

**Puntos clave:** las extensiones coinciden con las de la especificación 📘. Cualquier extensión que no sea de audio/vídeo se lee como texto.

### Ejecución real ✅

Con estas notas de prueba (inventadas):

```text
Reunión de seguimiento del proyecto web. Asisten Laura Martín, Pedro Gómez y Sara Ruiz.
Laura explica que el diseño de la portada está terminado. Pedro comenta que la API de pagos va con retraso
y se compromete a terminarla el viernes. Sara revisará las pruebas de accesibilidad antes del día 15.
Se acuerda hacer la próxima reunión el lunes a las 10.
```

la versión mejorada produjo (extracto; las respuestas de un modelo pueden variar entre ejecuciones):

```text
✓ Participantes extraídos: 3 personas
✓ Temas identificados: 4 temas
✓ Acciones extraídas: 3 items
✓ Minuta generada: 134 palabras
✓ Resumen creado: 29 palabras

👥 Participantes (3):
   • Laura Martín
   • Pedro Gómez
   • Sara Ruiz

📍 Temas tratados (4):
   • Diseño de la portada
   • Retraso en la API de pagos
   • Pruebas de accesibilidad
   • Próxima reunión

✅ Acciones acordadas (3):
   • Pedro terminará la API de pagos el viernes
   • Sara revisará las pruebas de accesibilidad antes del día 15
   • Próxima reunión el lunes a las 10

💡 RESUMEN EJECUTIVO:
   Reunión para seguimiento del proyecto web: se acordó finalizar la API de pagos el viernes, revisar accesibilidad antes del 15 y programar próxima reunión el lunes a las 10.
```

La minuta salió en Markdown e incluía huecos para rellenar como `**Fecha:** [Fecha de la reunión]`, porque las notas no traían fecha ni lugar ✅.

---

## Guía práctica

### ¿Cómo lo ejecuto?

Comprueba que `.env` (en la raíz del curso) contiene `OPENAI_API_KEY` y lanza:

```bash
python Tema4/4.2_procesador_reuniones_langgraph.py
```

Funciona igual desde PyCharm, la terminal o Claude Code, porque `load_dotenv()` busca el `.env` desde la carpeta del script.

### ¿Cómo pruebo el grafo sin el diálogo?

Importa el script (no ejecuta el bloque principal) y llama a las funciones directamente. Así se hizo la ejecución real de este documento ✅:

```python
import runpy

ns = runpy.run_path("Tema4/4.2_procesador_reuniones_langgraph.py", run_name="modulo")
app = ns["create_workflow"]()
resultado = ns["process_meeting_notes"]("Reunión con Ana y Luis. Ana revisará el presupuesto.", app)
ns["display_results"](resultado, 1)
```

### ¿Cómo pruebo sin gastar llamadas?

Sustituye `llm` por un modelo simulado de `langchain_core`, que devuelve respuestas fijas en orden. Todos los nodos comparten el mismo espacio global, así que basta con cambiarlo una vez:

```python
from langchain_core.language_models import FakeListChatModel

ns["extract_participants"].__globals__["llm"] = FakeListChatModel(responses=[
    "Ana García, Luis Pérez",
    "Presupuesto; Plazos",
    "Ana revisará el presupuesto | Luis contactará al proveedor",
    "Minuta de prueba",
    "Resumen breve",
])
```

### ¿Cómo veo el diagrama?

```python
print(ns["create_workflow"]().get_graph().draw_mermaid())
```

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `OpenAIError: Missing credentials...` al arrancar | No hay `OPENAI_API_KEY` en `.env` ni en el entorno. | Añádela al `.env` de la raíz del curso. |
| "No hay entorno gráfico disponible..." ✅ | tkinter no puede abrir ventanas. | Ejecuta en un entorno con pantalla, o usa la receta "sin el diálogo". |
| El programa termina con "No se seleccionó archivo." | Cancelaste el diálogo. | Elige un archivo. |
| "❌ Error en transcripción: ..." y el programa se detiene ✅ | Whisper no pudo transcribir (archivo, clave, red...). | Lee el mensaje; el programa ya no procesa el error como notas. |
| "El archivo no contiene texto que procesar." | Archivo vacío o transcripción vacía. | Revisa el archivo. |
| "⚠️ La minuta supera el límite..." ✅ | El modelo no respetó el límite del prompt. | Es un aviso; vuelve a ejecutar o ajusta el prompt. |
| La minuta trae huecos como `[Fecha de la reunión]` ✅ | Las notas no incluyen ese dato. | Inclúyelo en las notas (ver sugerencias pendientes). |

---

## Referencia

### Nodos

| Nodo | Lee | Escribe | Formato pedido | Conversión |
|---|---|---|---|---|
| `extract_participants` | `notes` | `participants` | Nombres separados por `,` | `split(',')` |
| `identify_topics` | `notes` | `topics` | 3-5 temas separados por `;` | `split(';')`, máximo 5 |
| `extract_actions` | `notes` | `action_items` | Acciones en una línea separadas por `\|` | saltos → `\|`, `split('\|')` o `[]` |
| `generate_minutes` | todo lo anterior + `notes` | `minutes` | Minuta ≤150 palabras | texto; aviso si >150 |
| `create_summary` | participantes, temas, acciones, minuta | `summary` | Resumen ≤30 palabras | texto; aviso si >30 |

### Funciones auxiliares

| Función | Entrada | Devuelve |
|---|---|---|
| `create_workflow()` | — | Grafo compilado |
| `transcribe_media_direct(file_path)` | Ruta de audio/vídeo | Transcripción (`str`); si falla, lanza `RuntimeError` |
| `process_meeting_notes(notes, app)` | Texto y grafo | Estado final |
| `display_results(result, meeting_num)` | Estado final y número | — (imprime) |

### `ChatOpenAI` (parámetros usados)

| Parámetro | Valor | Significado |
|---|---|---|
| `model` | `"gpt-4o-mini"` | Nombre del modelo de OpenAI. |
| `temperature` | `0.3` | Temperatura de muestreo. |
| `api_key` | (no se pasa) | Se lee de `OPENAI_API_KEY`, cargada desde `.env`. |

### Códigos de salida del programa

| Código | Cuándo |
|---|---|
| `0` | Proceso completo, o el usuario cancela el diálogo. |
| `1` | Sin entorno gráfico, error de transcripción o archivo sin texto. |

### Extensiones de audio/vídeo aceptadas

`.mp4`, `.mov`, `.m4a`, `.mp3`, `.wav`, `.mkv`, `.webm`. Cualquier otra se lee como texto.

---

## Explicación

### ¿Por qué cinco nodos y no un único prompt?

La especificación plantea la pregunta ("¿Debería implementarse como un único prompt o como múltiples nodos especializados?") 📘. Con nodos separados, cada prompt es corto y tiene un formato de salida claro, y los nodos de redacción reciben datos ya estructurados. A cambio, hay cinco llamadas al modelo por reunión en lugar de una.

### ¿Por qué un flujo secuencial?

Porque la minuta y el resumen dependen de las extracciones. Los tres extractores solo leen `notes` y no dependen entre sí; el script los ejecuta igualmente en fila, que es lo que pide la especificación 📘.

### ¿Por qué avisar y no recortar los textos largos?

Porque recortar una minuta o un resumen por la palabra 150 o 30 lo dejaría a medias. Con los temas sí se recorta, porque quitar el sexto tema deja una lista válida.

### ¿Por qué lanzar una excepción en vez de devolver el error?

Porque un texto de error tiene el mismo tipo que una transcripción (`str`), y el resto del programa no puede distinguirlos: el original llegaba a generar una minuta sobre el mensaje de error. Una excepción obliga a tratar el fallo.

### ¿Qué enfoque usar en cada caso?

| Necesidad | Enfoque |
|---|---|
| Pasos que dependen unos de otros | Aristas fijas en fila (como en el script) |
| Pasos independientes | Se podrían lanzar en paralelo (no se trata aquí) |
| Datos con formato fiable | Salida estructurada del modelo en vez de separadores (no se trata aquí) |
| Leer el texto de la respuesta | `response.text` |
| Probar sin coste | Modelo simulado (`FakeListChatModel`) |
| Fallo en un paso previo al grafo | Excepción y salida con código distinto de 0 |

### Cambios respecto al original

| # | Problema en el original | Cambio | Dónde |
|---|---|---|---|
| 1 | No cargaba `.env`; fallaba sin la variable de entorno | `from dotenv import load_dotenv` y `load_dotenv()` | Imports y BLOQUE 1 |
| 2 | Nodos anotados `-> State` | `-> dict` | Los cinco nodos |
| 3 | `.content` puede no ser texto | `response.text` | Los cinco nodos |
| 4 | Límites solo en el prompt | Máximo 5 temas; avisos si minuta >150 o resumen >30 palabras | `identify_topics`, `generate_minutes`, `create_summary` |
| 5 | Prompt de acciones contradictorio | Pide una sola línea con `\|`; los saltos de línea se convierten en `\|` | `extract_actions` |
| 6 | "No se identificaron" distinguía mayúsculas | Búsqueda con `lower()` | `extract_actions` |
| 7 | Huecos en la minuta si faltaban participantes o temas | Frases fijas | `generate_minutes` |
| 8 | Resumen con muy poca información | Recibe participantes, temas, acciones y minuta | `create_summary` |
| 9 | Traza larga sin entorno gráfico | Captura `TclError` y sale con código 1 | Bloque principal |
| 10 | f-string sin variables | Muestra el número de palabras | `create_summary` |
| 11 | El error de transcripción se procesaba como notas | Lanza `RuntimeError`; el programa se detiene | `transcribe_media_direct` y bloque principal |
| 12 | Se invocaba el grafo con texto vacío | Comprobación antes de procesar | Bloque principal |

Los prompts de `extract_participants`, `identify_topics` y `generate_minutes` son idénticos al original; solo cambian los de `extract_actions` y `create_summary` (comprobado comparando el código).

### Lo que este documento no cubre

- Salida estructurada (`with_structured_output`) y analizadores de salida.
- Ejecución en paralelo de nodos, aristas condicionales y reductores.
- La documentación de la API de Whisper de OpenAI (límites de tamaño, formatos, precios).
- El contenido del vídeo `Tema4/Recursos/Simulacion_reunion.mp4`.
- El documento `Tema4/Componentes_Fundamentales_De_LangGraph.md`, que no se ha usado como fuente.

### Observaciones sobre el archivo

- Las versiones generadas difieren del original **a propósito** (ver la tabla anterior); el original `procesador_reuniones_langgraph.py` se conserva sin tocar.
- Mejoras **no aplicadas** (anotadas en la versión comentada): salida estructurada en lugar de separadores y ejecución en paralelo de los extractores. Ambas cambiarían la estructura que pide la especificación.
- En la ejecución real, la minuta incluyó huecos como `[Fecha de la reunión]`. Se podría pedir en el prompt que omita los datos que no aparezcan en las notas; no se ha aplicado porque no estaba entre los problemas detectados en el original.
- El original tiene finales de línea Windows (CRLF); las versiones generadas los conservan.
- Sin rutas absolutas: no ha hecho falta la corrección con `RAIZ`.
- No se han detectado incoherencias entre los comentarios del original y el código.

---

## Autoevaluación

1. ¿Qué clave del estado rellena cada uno de los cinco nodos?
2. ¿Por qué `load_dotenv()` tiene que ir antes de crear `ChatOpenAI`?
3. ¿Qué diferencia hay entre `response.text` y `response.content`?
4. ¿Por qué `extract_participants` filtra con `if p.strip()`?
5. ¿Qué hace `extract_actions` si el modelo responde con una acción por línea?
6. ¿Qué información recibe ahora `create_summary` y qué recibía en el original?
7. ¿Por qué la minuta y el resumen avisan pero no recortan, y los temas sí se recortan?
8. ¿Qué ocurre ahora si la transcripción falla, y qué ocurría en el original?
9. ¿Qué hace `Tk().withdraw()` y qué pasa si no hay entorno gráfico?
10. ¿Por qué se puede importar el script sin que se abra el diálogo?

### Respuestas

1. `participants`, `topics`, `action_items`, `minutes` y `summary`, en ese orden.
2. Porque `ChatOpenAI` lee `OPENAI_API_KEY` al crearse; si la variable aún no está cargada, falla con `Missing credentials`.
3. `.text` devuelve siempre el texto como `str`; `.content` puede ser una lista de bloques en algunos modos.
4. Para descartar trozos vacíos (por ejemplo, si la respuesta está vacía o acaba en coma).
5. Convierte los saltos de línea en `|` antes de partir, así que cada acción queda en su propio elemento.
6. Ahora: todos los participantes, todos los temas, el texto de las acciones y la minuta. Antes: hasta 3 participantes, el primer tema y el número de acciones.
7. Recortar un texto lo dejaría a medias; quitar temas sobrantes deja una lista válida.
8. Ahora lanza `RuntimeError` y el programa sale con código 1. Antes devolvía `"Error: ..."` y ese texto se procesaba como notas.
9. Crea la ventana principal de tkinter y la oculta; sin entorno gráfico, se captura `TclError`, se muestra un mensaje y el programa sale con código 1.
10. Porque el bloque principal está dentro de `if __name__ == "__main__":`.

---

## Resumen

| Concepto | En una línea |
|---|---|
| Claves | `load_dotenv()` carga `OPENAI_API_KEY` desde `.env` antes de crear el modelo. |
| Estado | Seis claves: las notas y los cinco resultados. |
| Nodos extractores | Prompt con formato fijo → `invoke` → `.text` → `split` → lista. |
| Nodos redactores | Minuta con todo lo anterior; resumen con todo, incluida la minuta. |
| Límites | Máximo 5 temas en el código; avisos si los textos superan 150 y 30 palabras. |
| Grafo | Cadena fija de cinco nodos entre `START` y `END`. |
| Whisper | Transcripción con el SDK de OpenAI; si falla, el programa se detiene. |
| Entrada | Diálogo tkinter; audio/vídeo se transcribe, el resto se lee como texto; vacío → no se procesa. |

---

## Fuentes consultadas

- Graph API (LangGraph): https://docs.langchain.com/oss/python/langgraph/graph-api
- Referencia de `StateGraph`: https://reference.langchain.com/python/langgraph/graph/state/StateGraph
- Visualización de grafos: https://docs.langchain.com/oss/python/langgraph/graph-api-visualize
- Integración `ChatOpenAI`: https://docs.langchain.com/oss/python/integrations/chat/openai
- Referencia de `ChatOpenAI`: https://reference.langchain.com/python/integrations/langchain_openai/ChatOpenAI/
- Modelos en LangChain: https://docs.langchain.com/oss/python/langchain/models
- Código instalado del SDK `openai` 3.59.0 (`openai/resources/audio/transcriptions.py`), para el tipo de retorno con `response_format="text"`.
- Código instalado de `python-dotenv` 1.2.4 (`dotenv/main.py`), para la búsqueda del `.env` y el valor por defecto `override=False`.
- Especificación del proyecto: `Tema4/Sistema_de_Procesamiento_de_Reuniones_con_IA_y_LangGraph.md`.
- Archivos de origen: `Tema4/procesador_reuniones_langgraph.py` (original), `Tema4/4.2_procesador_reuniones_langgraph.py` (comentado y mejorado) y `Tema4/4.2_procesador_reuniones_langgraph_limpio.py` (limpio y mejorado).

*Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.*
