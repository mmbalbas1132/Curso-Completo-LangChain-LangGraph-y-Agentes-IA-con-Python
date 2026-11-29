# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Este script es la solución del proyecto "Sistema de Procesamiento de
# Reuniones": convierte notas o una grabación de una reunión en
# participantes, temas, acciones, minuta y resumen ejecutivo.
#
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (procesador_reuniones_langgraph.py) va marcado con
# "MEJORA n" y se resume en el bloque de SUGERENCIAS del final.
#
# - `StateGraph`, `START`, `END` (langgraph.graph): constructor del grafo y
#   nodos virtuales de entrada y salida (ver 4.1_primer_programa_langgraph.py).
# - `ChatOpenAI` (paquete `langchain-openai`): modelo de chat de OpenAI
#   envuelto por LangChain. Se usa con `.invoke(texto)` y devuelve un
#   `AIMessage` cuyo texto se obtiene con `.text`.
# - `TypedDict`, `List` (typing): para declarar el esquema del estado.
#   `List[str]` significa "lista de textos".
# - `os`: solo se usa para obtener la extensión del archivo elegido.
# - `Tk`, `filedialog`, `TclError` (tkinter, biblioteca estándar): ventana
#   del sistema para elegir un archivo y el error que lanza tkinter si no
#   puede abrir ventanas.
# - `openai`: SDK oficial de OpenAI. Se usa directamente (sin LangChain)
#   para transcribir audio con el modelo Whisper.
# - `load_dotenv` (paquete python-dotenv): carga las claves del archivo .env.
# ============================================================
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, List
import os
# MEJORA 9: se importa también TclError para avisar si no hay entorno gráfico.
from tkinter import Tk, filedialog, TclError
import openai
# MEJORA 1: cargar las claves del archivo .env.
from dotenv import load_dotenv

# ============================================================
# BLOQUE 1 — CLAVES Y MODELO DE LENGUAJE
# ------------------------------------------------------------
# MEJORA 1: load_dotenv() lee el archivo .env y carga sus variables
# (por ejemplo, OPENAI_API_KEY) como variables de entorno del proceso.
# Busca el .env empezando por la carpeta de este script y subiendo de
# carpeta en carpeta, así que encuentra el de la raíz del curso. No
# sobrescribe variables que ya estén definidas en el sistema.
# Va ANTES de crear el modelo, porque ChatOpenAI lee la clave al
# crearse: en el original, sin esta línea, el script fallaba aquí
# con "OpenAIError: Missing credentials" si la variable no estaba
# definida en el sistema.
#
# Se crea UN modelo que comparten los cinco nodos.
# - model="gpt-4o-mini": nombre del modelo de OpenAI.
# - temperature=0.3: temperatura de muestreo. Valores bajos dan
#   respuestas más deterministas; altos, más creativas.
# ============================================================
load_dotenv()

# Configuración
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# ============================================================
# BLOQUE 2 — ESQUEMA DEL ESTADO
# ------------------------------------------------------------
# Claves que viajan por el grafo:
# - notes:        texto de la reunión (notas o transcripción).
# - participants: lo rellena extract_participants.
# - topics:       lo rellena identify_topics.
# - action_items: lo rellena extract_actions.
# - minutes:      lo rellena generate_minutes.
# - summary:      lo rellena create_summary.
# Cada nodo devuelve solo su clave; las demás se conservan.
# ============================================================
# Definición del Estado
class State(TypedDict):
    notes: str
    participants: List[str]
    topics: List[str]
    action_items: List[str]
    minutes: str
    summary: str

# ============================================================
# BLOQUE 3 — NODOS DEL WORKFLOW
# ------------------------------------------------------------
# Los cinco nodos siguen el mismo patrón:
#   1) construyen un prompt (f-string) con datos del estado,
#   2) llaman al modelo con llm.invoke(prompt),
#   3) convierten el texto de la respuesta en el tipo que espera el
#      estado (lista o texto),
#   4) imprimen un mensaje de progreso, y
#   5) devuelven un diccionario SOLO con la clave que rellenan.
#
# MEJORA 2: se anotan con "-> dict" (el original ponía "-> State").
# Devuelven una actualización parcial, no el estado completo, que es
# lo que LangGraph espera; la anotación ahora lo dice.
#
# MEJORA 3: se lee la respuesta con `response.text` en lugar de
# `response.content`. Según la documentación de ChatOpenAI, `.text`
# devuelve siempre el texto como str, mientras que `.content` puede
# ser una lista de bloques en algunos modos.
#
# Ojo: las triples comillas conservan los espacios de sangría dentro
# del prompt; no afecta al funcionamiento.
# ============================================================
# ============= NODOS DEL WORKFLOW =============

def extract_participants(state: State) -> dict:
    """Extrae los participantes de la reunión."""
    # Pide los nombres separados por comas y da un ejemplo del formato.
    prompt = f"""
    De las siguientes notas de reunión, extrae SOLO los nombres de los participantes.
    
    Notas: {state['notes']}
    
    Responde ÚNICAMENTE con una lista de nombres separados por comas, sin explicaciones adicionales.
    Ejemplo: Juan García, María López, Carlos Ruiz
    """
    
    response = llm.invoke(prompt)
    # Parte el texto por comas, quita espacios (strip) y descarta los
    # trozos vacíos. Si el modelo responde con texto vacío, la lista
    # queda vacía.
    # Ojo: un nombre escrito como "García, Juan" se partiría en dos.
    participants = [p.strip() for p in response.text.split(',') if p.strip()]
    
    print(f"✓ Participantes extraídos: {len(participants)} personas")
    
    return {
        'participants': participants
    }

def identify_topics(state: State) -> dict:
    """Identifica los temas principales discutidos."""
    # Pide 3-5 temas separados por punto y coma.
    prompt = f"""
    Identifica los 3-5 temas principales discutidos en esta reunión.
    
    Notas: {state['notes']}
    
    Responde SOLO con los temas separados por punto y coma (;).
    Ejemplo: Arquitectura del sistema; Plazos de entrega; Asignación de tareas
    """
    
    response = llm.invoke(prompt)
    topics = [t.strip() for t in response.text.split(';') if t.strip()]
    # MEJORA 4: el máximo de 5 temas, que en el original solo se pedía
    # en el prompt, ahora también se aplica en el código: si el modelo
    # devuelve más, se conservan los 5 primeros.
    topics = topics[:5]
    
    print(f"✓ Temas identificados: {len(topics)} temas")
    
    return {
        'topics': topics
    }

def extract_actions(state: State) -> dict:
    """Extrae las acciones acordadas y sus responsables."""
    # MEJORA 5: el original pedía a la vez "una acción por línea" y
    # "separadas por |". Ahora el prompt pide una sola línea con "|",
    # sin contradicción.
    prompt = f"""
    Extrae las acciones específicas acordadas en la reunión, incluyendo el responsable si se menciona.
    
    Notas: {state['notes']}
    
    Formato de respuesta: todas las acciones en una sola línea, separadas por |
    Ejemplo: María se encargará del backend | Carlos preparará el plan de testing | Próxima reunión el lunes
    
    Si no hay acciones claras, responde con: "No se identificaron acciones específicas"
    """
    
    response = llm.invoke(prompt)
    # MEJORA 5 (cont.): por si el modelo usa saltos de línea de todos
    # modos, se convierten en "|" antes de partir. En el original, una
    # respuesta "una acción por línea" acababa en UN solo elemento.
    texto = response.text.replace('\n', '|')
    
    # MEJORA 6: la frase de "sin acciones" se busca sin distinguir
    # mayúsculas (lower()), por si el modelo la escribe de otra forma.
    if "no se identificaron" in texto.lower():
        action_items = []
    else:
        action_items = [a.strip() for a in texto.split('|') if a.strip()]
    
    print(f"✓ Acciones extraídas: {len(action_items)} items")
    
    return {
        'action_items': action_items
    }

def generate_minutes(state: State) -> dict:
    """Genera una minuta formal de la reunión."""
    # Prepara los resultados de los nodos anteriores como texto:
    # - participantes unidos por comas;
    # - temas y acciones unidos por "salto de línea + viñeta", para que
    #   cada uno salga en su línea dentro del prompt.
    # MEJORA 7: si no hay participantes o temas, se usa una frase fija
    # (en el original quedaba un hueco o una viñeta vacía).
    participants_str = ", ".join(state['participants']) if state['participants'] else "No identificados"
    topics_str = "\n• ".join(state['topics']) if state['topics'] else "No se identificaron temas"
    actions_str = "\n• ".join(state['action_items']) if state['action_items'] else "No se definieron acciones específicas"
    
    # La minuta recibe los resultados de los tres nodos anteriores Y las
    # notas originales.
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
    minutes = response.text
    
    # Cuenta palabras partiendo el texto por espacios (split): es una
    # medida aproximada.
    # MEJORA 4 (cont.): si se supera el límite de 150, se avisa. No se
    # recorta, para no dejar la minuta a medias.
    palabras = len(minutes.split())
    print(f"✓ Minuta generada: {palabras} palabras")
    if palabras > 150:
        print("⚠️ La minuta supera el límite de 150 palabras")
    
    return {
        'minutes': minutes
    }

def create_summary(state: State) -> dict:
    """Crea un resumen ejecutivo ultra-breve."""
    # MEJORA 8: el original solo pasaba 3 participantes, el primer tema
    # y el NÚMERO de acciones. Ahora el resumen recibe toda la
    # información procesada (participantes, temas, acciones y minuta),
    # como pide la especificación del proyecto.
    prompt = f"""
    Crea un resumen ejecutivo de MÁXIMO 2 líneas (30 palabras) que capture la esencia de esta reunión.
    
    Participantes: {', '.join(state['participants']) or 'No identificados'}
    Temas: {'; '.join(state['topics']) or 'General'}
    Acciones acordadas: {' | '.join(state['action_items']) or 'Ninguna'}
    Minuta: {state['minutes']}
    
    El resumen debe ser conciso y directo al punto. Responde solo con el resumen.
    """
    
    response = llm.invoke(prompt)
    summary = response.text
    
    # MEJORA 4 (cont.): aviso si se supera el límite de 30 palabras.
    palabras = len(summary.split())
    # MEJORA 10: el original usaba un f-string sin variables; ahora
    # muestra el número de palabras.
    print(f"✓ Resumen creado: {palabras} palabras")
    if palabras > 30:
        print("⚠️ El resumen supera el límite de 30 palabras")
    
    return {
        'summary': summary
    }

# ============================================================
# BLOQUE 4 — CONSTRUCCIÓN DEL GRAFO
# ------------------------------------------------------------
# create_workflow() registra los cinco nodos, los conecta en fila y
# devuelve el grafo compilado (listo para invoke):
#
#   START -> extract_participants -> identify_topics -> extract_actions
#         -> generate_minutes -> create_summary -> END
#
# El orden importa: generate_minutes usa lo que escriben los tres
# primeros nodos, y create_summary usa además la minuta.
# ============================================================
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

# ============================================================
# BLOQUE 5 — FUNCIONES DE PROCESAMIENTO
# ------------------------------------------------------------
# Funciones auxiliares fuera del grafo:
# - transcribe_media_direct: audio/vídeo -> texto con Whisper.
# - process_meeting_notes:   prepara el estado inicial e invoca el grafo.
# - display_results:         imprime el resultado por pantalla.
# ============================================================
# ============= FUNCIONES DE PROCESAMIENTO =============

def transcribe_media_direct(file_path: str) -> str:
    """Transcribe usando directamente la API de OpenAI Whisper."""
    try:
        print("🎙️ Transcribiendo con OpenAI Whisper API directa...")
        
        # Cliente del SDK de OpenAI (no es LangChain).
        client = openai.OpenAI()  # Usa OPENAI_API_KEY del entorno
        
        # Abre el archivo en modo binario ("rb") y lo envía a Whisper:
        # - model="whisper-1": modelo de transcripción.
        # - language="es": idioma del audio.
        # - prompt: texto de contexto para orientar la transcripción.
        # - response_format="text": con este valor el SDK instalado
        #   (openai 3.59.0) declara que devuelve un str, por eso se le
        #   puede aplicar len() (comprobado leyendo el código del SDK).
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
        # MEJORA 11: el original devolvía el texto "Error: ..." y ese
        # texto se procesaba después como si fueran las notas. Ahora se
        # lanza una excepción (RuntimeError) que conserva la causa
        # original ("from e") y el bloque principal detiene el programa.
        raise RuntimeError(f"No se pudo transcribir el archivo: {e}") from e

def process_meeting_notes(notes: str, app):
    """Procesa una nota de reunión individual."""
    # Estado inicial: las notas y el resto de claves vacías. Las claves
    # vacías no son obligatorias para LangGraph (invocar solo con "notes"
    # también funciona), pero dejan claro qué se rellenará.
    initial_state = {
        'notes': notes,
        'participants': [],
        'topics': [],
        'action_items': [],
        'minutes': '',
        'summary': ''
    }
    
    print("\n" + "="*60)
    print("🔄 Procesando nota de reunión...")
    print("="*60)
    
    # invoke() ejecuta los cinco nodos en orden y devuelve el estado final.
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
    
    print(f"\n📄 MINUTA FORMAL:")
    print("-"*40)
    print(result['minutes'])
    print("-"*40)
    
    print(f"\n💡 RESUMEN EJECUTIVO:")
    print(f"   {result['summary']}")
    
    print("\n" + "="*60)

# ============================================================
# BLOQUE 6 — DEMOSTRACIÓN
# ------------------------------------------------------------
# `if __name__ == "__main__":` hace que este bloque solo se ejecute al
# lanzar el archivo directamente, no al importarlo desde otro módulo.
# Pasos: 1) crear el grafo, 2) elegir un archivo, 3) obtener el texto
# (transcripción o lectura), 4) procesarlo y 5) mostrar el resultado.
# ============================================================
# ============= DEMOSTRACIÓN =============

if __name__ == "__main__":
    app = create_workflow()

    # Pequeña interfaz gráfica: selector de archivo
    # Tk() crea la ventana principal de tkinter y withdraw() la oculta:
    # solo queremos el diálogo de "abrir archivo".
    # MEJORA 9: si no hay entorno gráfico, tkinter lanza TclError; se
    # captura para mostrar un mensaje claro en vez de una traza larga.
    try:
        Tk().withdraw()
    except TclError:
        print("❌ No hay entorno gráfico disponible para el selector de archivos.")
        raise SystemExit(1)
    file_path = filedialog.askopenfilename(
        title="Selecciona un vídeo o transcripción",
        filetypes=[
            ("Vídeo/Audio", "*.mp4 *.mov *.m4a *.mp3 *.wav *.mkv *.webm"),
            ("Texto", "*.txt *.md")
        ]
    )

    # Si el usuario cancela, askopenfilename devuelve "" y el programa
    # termina sin error (SystemExit(0)).
    if not file_path:
        print("No se seleccionó archivo.")
        raise SystemExit(0)

    # Decide por la extensión (en minúsculas): audio/vídeo -> transcribir;
    # cualquier otra -> leer como texto UTF-8. errors="ignore" descarta los
    # caracteres que no se puedan decodificar en vez de fallar.
    ext = os.path.splitext(file_path)[1].lower()
    media_exts = {".mp4", ".mov", ".m4a", ".mp3", ".wav", ".mkv", ".webm"}

    if ext in media_exts:
        # MEJORA 11 (cont.): si la transcripción falla, se detiene el
        # programa con código 1 en lugar de procesar el mensaje de error.
        try:
            notes = transcribe_media_direct(file_path)
        except RuntimeError:
            raise SystemExit(1)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            notes = f.read()

    # MEJORA 12: si no hay texto que procesar (archivo vacío o
    # transcripción vacía), se avisa y se para, sin gastar llamadas al
    # modelo.
    if not notes.strip():
        print("❌ El archivo no contiene texto que procesar.")
        raise SystemExit(1)

    result = process_meeting_notes(notes, app)
    display_results(result, 1)


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Cargar el archivo .env con load_dotenv(). APLICADO (MEJORA 1).
#
# 2) Anotar los nodos con "-> dict". APLICADO (MEJORA 2).
#
# 3) Usar response.text en lugar de response.content.
#    APLICADO (MEJORA 3).
#
# 4) Aplicar en el código los límites del prompt: máximo 5 temas
#    (se recorta) y aviso si la minuta pasa de 150 palabras o el
#    resumen de 30. APLICADO (MEJORA 4).
#
# 5) Corregir la contradicción del prompt de extract_actions y partir
#    también por saltos de línea. APLICADO (MEJORA 5).
#
# 6) Detectar "no se identificaron" sin distinguir mayúsculas.
#    APLICADO (MEJORA 6).
#
# 7) Frases fijas cuando no hay participantes o temas en la minuta.
#    APLICADO (MEJORA 7).
#
# 8) Pasar toda la información procesada a create_summary.
#    APLICADO (MEJORA 8).
#
# 9) Mensaje claro si no hay entorno gráfico. APLICADO (MEJORA 9).
#
# 10) Quitar el f-string sin variables. APLICADO (MEJORA 10).
#
# 11) No procesar el mensaje de error de la transcripción como notas.
#     APLICADO (MEJORA 11).
#
# 12) No invocar el grafo con un texto vacío. APLICADO (MEJORA 12).
#
# 13) Pedir al modelo una salida estructurada (with_structured_output)
#     en lugar de separadores, para no depender de split(). Cambiaría la
#     estructura del script. No lo aplico.
#
# 14) Los tres extractores solo leen "notes" y podrían ejecutarse en
#     paralelo. Cambiaría el grafo que pide la especificación.
#     No lo aplico.
#
# Incoherencias comentarios/código: no se han detectado.
