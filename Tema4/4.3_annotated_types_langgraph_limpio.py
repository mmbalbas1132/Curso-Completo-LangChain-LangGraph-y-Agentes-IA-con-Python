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

# ============= NODOS DEL WORKFLOW =============

# Parte la respuesta por el separador y por saltos de línea; quita viñetas y líneas de título ("...:").
def dividir_respuesta(texto: str, separador: str) -> list[str]:
    elementos = []
    for linea in texto.splitlines():
        for parte in linea.split(separador):
            parte = parte.strip().lstrip("-•*").strip()
            if parte and not parte.endswith(":"):
                elementos.append(parte)
    return elementos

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

def identify_topics(state: State) -> dict:
    """Identifica los temas principales discutidos."""
    prompt = f"""
    Identifica los 3-5 temas principales discutidos en esta reunión.

    Notas: {state['notes']}

    Responde SOLO con los temas separados por punto y coma (;).
    Ejemplo: Arquitectura del sistema; Plazos de entrega; Asignación de tareas
    """

    response = llm.invoke(prompt)
    # Como mucho MAX_TEMAS temas, aunque el modelo devuelva más.
    topics = dividir_respuesta(response.content, ';')[:MAX_TEMAS]

    print(f"✓ Temas identificados: {len(topics)} temas")

    return {
        'topics': topics,
        'logs': ["Paso 2 completado"]
    }

def extract_actions(state: State) -> dict:
    """Extrae las acciones acordadas y sus responsables."""
    prompt = f"""
    Extrae las acciones específicas acordadas en la reunión, incluyendo el responsable si se menciona.

    Notas: {state['notes']}

    Formato de respuesta: todas las acciones en una sola línea, separadas por |
    Ejemplo: María se encargará del backend | Carlos preparará el plan de testing | Próxima reunión el lunes

    Si no hay acciones claras, responde con: "No se identificaron acciones específicas"
    """

    response = llm.invoke(prompt)
    respuesta = response.content.strip()

    # Solo cuenta como "sin acciones" si la respuesta ES esa frase (sin mayúsculas, comillas ni punto final).
    if respuesta.strip('"').rstrip(".").lower() == "no se identificaron acciones específicas":
        action_items = []
    else:
        action_items = dividir_respuesta(respuesta, '|')

    print(f"✓ Acciones extraídas: {len(action_items)} items")

    return {
        'action_items': action_items,
        'logs': ["Paso 3 completado"]
    }

def generate_minutes(state: State) -> dict:
    """Genera una minuta formal de la reunión."""
    # Une las listas en texto para el prompt.
    participants_str = ", ".join(state['participants'])
    topics_str = "\n• ".join(state['topics'])
    actions_str = "\n• ".join(state['action_items']) if state['action_items'] else "No se definieron acciones específicas"

    prompt = f"""
    Genera una minuta formal y profesional basándote en la siguiente información:

    PARTICIPANTES: {participants_str}

    TEMAS DISCUTIDOS:
    • {topics_str}

    ACCIONES ACORDADAS:
    • {actions_str}

    NOTAS ORIGINALES: {state['notes']}

    Genera una minuta profesional de máximo 150 palabras que incluya:
    1. Encabezado con tipo de reunión
    2. Lista de asistentes
    3. Puntos principales discutidos
    4. Acuerdos y próximos pasos

    Usa un tono formal y estructura clara.
    """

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

def create_summary(state: State) -> dict:
    """Crea un resumen ejecutivo ultra-breve."""
    prompt = f"""
    Crea un resumen ejecutivo de MÁXIMO 2 líneas (30 palabras) que capture la esencia de esta reunión.

    Participantes: {', '.join(state['participants'][:3])}{'...' if len(state['participants']) > 3 else ''}
    Tema principal: {state['topics'][0] if state['topics'] else 'General'}
    Acciones clave: {len(state['action_items'])} acciones definidas

    El resumen debe ser conciso y directo al punto.
    """

    response = llm.invoke(prompt)
    palabras = len(response.content.split())

    print("✓ Resumen creado")
    if palabras > MAX_PALABRAS_RESUMEN:
        print(f"⚠️ El resumen supera las {MAX_PALABRAS_RESUMEN} palabras pedidas ({palabras})")

    return {
        'summary': response.content,
        'logs': ["Paso 5 completado"]
    }

# ============= CONSTRUCCIÓN DEL GRAFO =============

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

# ============= FUNCIONES DE PROCESAMIENTO =============

# Devuelve el texto transcrito, o None si falla (así el error no se procesa como notas).
def transcribe_media_direct(file_path: str) -> str | None:
    """Transcribe usando directamente la API de OpenAI Whisper."""
    try:
        print("🎙️ Transcribiendo con OpenAI Whisper API directa...")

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

        print(f"✓ Transcripción completada: {len(transcript)} caracteres")
        return transcript

    except Exception as e:
        print(f"❌ Error en transcripción: {e}")
        return None

def process_meeting_notes(notes: str, app):
    """Procesa una nota de reunión individual."""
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

    print("\n" + "="*60)
    print("🔄 Procesando nota de reunión...")
    print("="*60)

    result = app.invoke(initial_state)
    return result

def display_results(result: State, meeting_num: int):
    """Muestra los resultados de forma estructurada."""
    print(f"\n📋 RESULTADOS - REUNIÓN #{meeting_num}")
    print("-"*60)

    print(f"\n👥 Participantes ({len(result['participants'])}):")
    for p in result['participants']:
        print(f"   • {p}")

    print(f"\n📍 Temas tratados ({len(result['topics'])}):")
    for t in result['topics']:
        print(f"   • {t}")

    print(f"\n✅ Acciones acordadas ({len(result['action_items'])}):")
    if result['action_items']:
        for a in result['action_items']:
            print(f"   • {a}")
    else:
        print("   • No se definieron acciones específicas")

    print("\n📄 MINUTA FORMAL:")
    print("-"*40)
    print(result['minutes'])
    print("-"*40)

    print("\n💡 RESUMEN EJECUTIVO:")
    print(f"   {result['summary']}")

    print("\n" + "="*60)

    # Historial acumulado por el reducer: un mensaje por cada uno de los cinco nodos.
    print(result['logs'])

# ============= DEMOSTRACIÓN =============

if __name__ == "__main__":
    app = create_workflow()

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

    if not file_path:
        print("No se seleccionó archivo.")
        raise SystemExit(0)

    # Audio/vídeo se transcribe con Whisper; texto se lee tal cual.
    ext = os.path.splitext(file_path)[1].lower()
    media_exts = {".mp4", ".mov", ".m4a", ".mp3", ".wav", ".mkv", ".webm"}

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

    result = process_meeting_notes(notes, app)
    display_results(result, 1)
