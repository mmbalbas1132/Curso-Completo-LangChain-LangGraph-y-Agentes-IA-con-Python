# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Este script procesa una reunión (notas de texto o grabación) con un
# grafo de LangGraph de cinco nodos: participantes, temas, acciones,
# minuta y resumen ejecutivo. Su novedad es la clave 'logs' del estado,
# que usa un REDUCER (ver BLOQUE 2) para ACUMULAR mensajes en lugar de
# sustituirlos.
#
# Versión MEJORADA a petición del usuario: el modelo de chat es DeepSeek
# en lugar de OpenAI. El cambio va marcado con "MEJORA 1" y se resume
# en las SUGERENCIAS del final.
#
# - StateGraph, START, END (langgraph.graph): constructor del grafo y
#   nodos virtuales de entrada (START) y salida (END).
# - ChatOpenAI (paquete langchain-openai): modelo de chat de OpenAI.
#   MEJORA 1: su import queda COMENTADO (no se ejecuta); se sustituye por:
# - ChatDeepSeek (paquete langchain-deepseek): modelo de chat de DeepSeek
#   envuelto por LangChain. Se usa igual: .invoke(texto) devuelve un
#   mensaje cuyo contenido se lee con .content.
# - TypedDict, List, Annotated (typing):
#   * TypedDict: diccionario con claves y tipos fijos. Sirve para
#     declarar el esquema del estado.
#   * List[str]: "lista de textos".
#   * Annotated[tipo, extra]: un tipo con un dato extra pegado. LangGraph
#     lee ese dato extra como el reducer de la clave.
# - os: solo se usa para sacar la extensión del archivo elegido.
# - Tk, filedialog (tkinter, biblioteca estándar): ventana del sistema
#   para elegir un archivo.
# - openai: SDK oficial de OpenAI. Se usa directamente (sin LangChain)
#   para transcribir audio con Whisper. Se mantiene: DeepSeek no admite
#   entrada de audio, así que no hay sustituto (ver BLOQUE 9).
# - add (operator, biblioteca estándar): la función add(a, b) equivale a
#   a + b. Con listas, a + b es la CONCATENACIÓN: [1] + [2] -> [1, 2].
# - load_dotenv (paquete python-dotenv): carga las claves del archivo .env.
# ============================================================
from langgraph.graph import StateGraph, START, END
# from langchain_openai import ChatOpenAI
# MEJORA 1: se usa DeepSeek en lugar de OpenAI para el modelo de chat.
from langchain_deepseek import ChatDeepSeek
from typing import TypedDict, List, Annotated
import os
from tkinter import Tk, filedialog
import openai
from operator import add
from dotenv import load_dotenv

# ============================================================
# BLOQUE 1 — CLAVES Y MODELO DE LENGUAJE
# ------------------------------------------------------------
# load_dotenv() (paquete python-dotenv) lee el archivo .env y carga sus variables
# (aquí, DEEPSEEK_API_KEY para el chat y OPENAI_API_KEY para Whisper)
# como variables de entorno del proceso.
# Busca el .env empezando por la carpeta de este script y subiendo de
# carpeta en carpeta, así que encuentra el de la raíz del curso. No
# sobrescribe variables que ya estén definidas en el sistema.
# Va antes de crear modelos o clientes, porque estos leen la clave al crearse.
# (El original no tenía esta línea: se ha añadido por la regla de claves.)
#
# Después se crea UN modelo que comparten los cinco nodos.
# MEJORA 1: la línea de ChatOpenAI queda comentada y se crea un
# ChatDeepSeek con la misma temperatura:
# - model="deepseek-chat": nombre del modelo general de DeepSeek
#   (la documentación cita también "deepseek-reasoner", que no admite
#   llamada a herramientas ni salida estructurada).
# - La clave se lee de la variable DEEPSEEK_API_KEY. Ojo: si no está
#   definida, ChatDeepSeek falla al crearse (comprobado al ejecutar).
# - temperature=0.3: temperatura de muestreo. Valores bajos dan
#   respuestas más deterministas; altos, más variadas.
# ============================================================
load_dotenv()

# Configuración
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
# MEJORA 1: modelo de DeepSeek; los nodos lo usan sin ningún otro cambio.
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# ============================================================
# BLOQUE 2 — ESQUEMA DEL ESTADO Y REDUCER
# ------------------------------------------------------------
# El ESTADO es el diccionario que recorre el grafo. Cada nodo lo recibe
# y devuelve una ACTUALIZACIÓN PARCIAL: solo las claves que cambia.
#
# ¿Cómo se mezcla esa actualización con el estado? Cada clave tiene un
# REDUCER: una función reducer(izquierda, derecha) donde
#   izquierda = valor actual de la clave en el estado
#   derecha   = valor que devuelve el nodo para esa clave
# y el resultado es el nuevo valor.
#
# - Claves sin reducer (notes, participants, topics, action_items,
#   minutes, summary): reducer por defecto = SUSTITUIR. El valor nuevo
#   reemplaza al anterior.
# - logs: Annotated[list[str], add] -> el reducer es operator.add, es
#   decir, estado['logs'] + lo_que_devuelve_el_nodo. Las listas se
#   CONCATENAN y el historial crece paso a paso:
#     []  + ["Paso 1 completado"]  -> ["Paso 1 completado"]
#     ["Paso 1 completado"] + ["Paso 2 completado"]
#         -> ["Paso 1 completado", "Paso 2 completado"]
#
# Ojo: como el reducer suma listas, los nodos deben devolver 'logs' como
# LISTA (["Paso 1 completado"]), no como texto suelto. Con un str
# LangGraph lanza TypeError (can only concatenate list (not "str") to
# list); comprobado al ejecutar.
# Ojo: sin el Annotated (logs: list[str]) cada nodo SUSTITUIRÍA el
# historial y al final solo quedaría el último mensaje; también
# comprobado al ejecutar.
# ============================================================
# Definición del Estado
class State(TypedDict):
    notes: str
    participants: List[str]
    topics: List[str]
    action_items: List[str]
    minutes: str
    summary: str
    logs: Annotated[list[str], add]

# ============= NODOS DEL WORKFLOW =============

# ============================================================
# BLOQUE 3 — NODO extract_participants
# ------------------------------------------------------------
# Patrón común de los tres nodos extractores (BLOQUES 3, 4 y 5):
#   1) construir un prompt con un f-string que incluye state['notes'];
#   2) llamar al modelo con llm.invoke(prompt);
#   3) partir el texto de la respuesta por un separador con split();
#   4) devolver SOLO las claves que rellena + un mensaje en 'logs'.
#
# Ojo: la anotación '-> State' no coincide con lo que se devuelve: el
# nodo devuelve una actualización parcial (2 claves), no un State
# completo. Python no comprueba las anotaciones al ejecutar, así que el
# script funciona igual (ver SUGERENCIAS).
# ============================================================
def extract_participants(state: State) -> State:
    """Extrae los participantes de la reunión."""
    prompt = f"""
    De las siguientes notas de reunión, extrae SOLO los nombres de los participantes.
    
    Notas: {state['notes']}
    
    Responde ÚNICAMENTE con una lista de nombres separados por comas, sin explicaciones adicionales.
    Ejemplo: Juan García, María López, Carlos Ruiz
    """
    
    response = llm.invoke(prompt)
    # Respuesta 'a, b, c' -> se parte por comas, se quitan espacios con
    # strip() y se descartan los elementos vacíos (if p.strip()).
    participants = [p.strip() for p in response.content.split(',') if p.strip()]
    
    print(f"✓ Participantes extraídos: {len(participants)} personas")
    
    return {
        'participants': participants,
        # Se devuelve una LISTA de un elemento: el reducer add la concatenará
        # a lo que ya hubiera en state['logs'] (ver BLOQUE 2).
        'logs': ["Paso 1 completado"]
    }

# ============================================================
# BLOQUE 4 — NODO identify_topics
# ------------------------------------------------------------
# Mismo patrón que el BLOQUE 3, con punto y coma (;) como separador.
# Ojo: el prompt pide 3-5 temas, pero el código no lo comprueba: se
# acepta los que devuelva el modelo.
# ============================================================
def identify_topics(state: State) -> State:
    """Identifica los temas principales discutidos."""
    prompt = f"""
    Identifica los 3-5 temas principales discutidos en esta reunión.
    
    Notas: {state['notes']}
    
    Responde SOLO con los temas separados por punto y coma (;).
    Ejemplo: Arquitectura del sistema; Plazos de entrega; Asignación de tareas
    """
    
    response = llm.invoke(prompt)
    topics = [t.strip() for t in response.content.split(';') if t.strip()]
    
    print(f"✓ Temas identificados: {len(topics)} temas")
    
    return {
        'topics': topics,
        'logs': ["Paso 2 completado"]
    }

# ============================================================
# BLOQUE 5 — NODO extract_actions
# ------------------------------------------------------------
# Mismo patrón, con barra vertical (|) como separador.
# Si el modelo responde con la frase acordada para "no hay acciones",
# la lista queda vacía.
# Ojo: el prompt dice "Una acción por línea" y a la vez "separadas
# por |"; el código solo parte por |. Si el modelo pusiera una acción
# por línea sin |, todas quedarían en un único elemento.
# Ojo: la comprobación "No se identificaron" distingue mayúsculas.
# ============================================================
def extract_actions(state: State) -> State:
    """Extrae las acciones acordadas y sus responsables."""
    prompt = f"""
    Extrae las acciones específicas acordadas en la reunión, incluyendo el responsable si se menciona.
    
    Notas: {state['notes']}
    
    Formato de respuesta: Una acción por línea, separadas por |
    Ejemplo: María se encargará del backend | Carlos preparará el plan de testing | Próxima reunión el lunes
    
    Si no hay acciones claras, responde con: "No se identificaron acciones específicas"
    """
    
    response = llm.invoke(prompt)
    
    if "No se identificaron" in response.content:
        action_items = []
    else:
        action_items = [a.strip() for a in response.content.split('|') if a.strip()]
    
    print(f"✓ Acciones extraídas: {len(action_items)} items")
    
    return {
        'action_items': action_items,
        'logs': ["Paso 3 completado"]
    }

# ============================================================
# BLOQUE 6 — NODO generate_minutes
# ------------------------------------------------------------
# Usa lo que rellenaron los nodos anteriores (participants, topics,
# action_items) para pedir una minuta formal. Primero convierte las
# listas en texto:
# - ", ".join(lista)    -> "Ana, Luis"
# - "\n• ".join(lista)  -> un elemento por línea, precedido de •
#   (el primer • ya está escrito en el prompt).
# Devuelve solo 'minutes'.
# Ojo: este nodo NO escribe en 'logs'; por eso el historial final solo
# tiene tres mensajes (pasos 1 a 3), aunque el grafo tiene cinco nodos.
# Ojo: el prompt pide "máximo 150 palabras", pero el código no lo
# comprueba; el print solo informa del número de palabras.
# ============================================================
def generate_minutes(state: State) -> State:
    """Genera una minuta formal de la reunión."""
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
    
    print(f"✓ Minuta generada: {len(response.content.split())} palabras")
    
    return {
        'minutes': response.content
    }

# ============================================================
# BLOQUE 7 — NODO create_summary
# ------------------------------------------------------------
# Resumen ejecutivo a partir de un extracto del estado: los tres
# primeros participantes (con '...' si hay más), el primer tema (o
# 'General' si no hay temas) y el NÚMERO de acciones.
# Ojo: no recibe la minuta ni las notas, solo ese extracto.
# Devuelve solo 'summary' y tampoco escribe en 'logs'.
# ============================================================
def create_summary(state: State) -> State:
    """Crea un resumen ejecutivo ultra-breve."""
    prompt = f"""
    Crea un resumen ejecutivo de MÁXIMO 2 líneas (30 palabras) que capture la esencia de esta reunión.
    
    Participantes: {', '.join(state['participants'][:3])}{'...' if len(state['participants']) > 3 else ''}
    Tema principal: {state['topics'][0] if state['topics'] else 'General'}
    Acciones clave: {len(state['action_items'])} acciones definidas
    
    El resumen debe ser conciso y directo al punto.
    """
    
    response = llm.invoke(prompt)
    
    print(f"✓ Resumen creado")
    
    return {
        'summary': response.content
    }

# ============= CONSTRUCCIÓN DEL GRAFO =============

# ============================================================
# BLOQUE 8 — CONSTRUCCIÓN DEL GRAFO
# ------------------------------------------------------------
# - StateGraph(State): constructor del grafo, parametrizado con el
#   esquema del estado (y, con él, con sus reducers).
# - add_node(nombre, función): registra cada nodo con un nombre.
# - add_edge(origen, destino): transición fija de un nodo al siguiente.
#   START es la entrada virtual que entrega la entrada del usuario al
#   grafo; END marca el final.
# - compile(): comprueba la estructura y devuelve el grafo ejecutable
#   (se ejecuta con .invoke(estado_inicial)). Hay que compilar antes
#   de invocar.
#
# Flujo secuencial:
#   START -> extract_participants -> identify_topics -> extract_actions
#         -> generate_minutes -> create_summary -> END
# ============================================================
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

# ============================================================
# BLOQUE 9 — TRANSCRIPCIÓN CON WHISPER
# ------------------------------------------------------------
# Esta parte sigue usando OpenAI aunque el chat sea DeepSeek: la
# documentación de ChatDeepSeek indica que no admite entrada de audio.
# Si el archivo elegido es audio o vídeo, se transcribe con el modelo
# whisper-1 de OpenAI llamando al SDK openai directamente (no es
# LangChain). openai.OpenAI() necesita la clave OPENAI_API_KEY, que
# load_dotenv() ha cargado en el BLOQUE 1.
# Ojo: los parámetros de client.audio.transcriptions.create pertenecen
# a la API de OpenAI, no a LangChain; no se han contrastado aquí.
# Ojo: si falla, la función NO lanza el error: devuelve el texto
# "Error: ..." y el programa lo procesa como si fueran las notas.
# ============================================================
def transcribe_media_direct(file_path: str) -> str:
    """Transcribe usando directamente la API de OpenAI Whisper."""
    try:
        print("🎙️ Transcribiendo con OpenAI Whisper API directa...")
        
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
        return f"Error: {str(e)}"

# ============================================================
# BLOQUE 10 — PROCESAR Y MOSTRAR
# ------------------------------------------------------------
# process_meeting_notes: arma el estado inicial con TODAS las claves
# (listas vacías y textos vacíos) y ejecuta el grafo con app.invoke().
# El resultado es el estado final completo (un diccionario).
# 'logs' empieza como [] y el reducer le va añadiendo los mensajes.
#
# display_results: imprime cada parte del resultado y, al final, la
# lista 'logs' tal cual, para ver el historial acumulado por el reducer:
#   ['Paso 1 completado', 'Paso 2 completado', 'Paso 3 completado']
# (salida obtenida al ejecutar con un modelo simulado).
# ============================================================
def process_meeting_notes(notes: str, app):
    """Procesa una nota de reunión individual."""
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
    
    print(f"\n📄 MINUTA FORMAL:")
    print("-"*40)
    print(result['minutes'])
    print("-"*40)
    
    print(f"\n💡 RESUMEN EJECUTIVO:")
    print(f"   {result['summary']}")
    
    print("\n" + "="*60)

    # Historial acumulado: un mensaje por cada nodo que escribió en 'logs'.
    print(result['logs'])

# ============= DEMOSTRACIÓN =============

# ============================================================
# BLOQUE 11 — PROGRAMA PRINCIPAL
# ------------------------------------------------------------
# Solo se ejecuta al lanzar el script directamente (no al importarlo).
# 1) Compila el grafo.
# 2) Abre un diálogo para elegir un archivo; Tk().withdraw() oculta la
#    ventana principal vacía de tkinter. Si se cancela, file_path
#    queda vacío y el programa termina con SystemExit(0).
# 3) Según la extensión: audio/vídeo -> transcripción (BLOQUE 9);
#    cualquier otro archivo -> se lee como texto UTF-8 (errors="ignore"
#    descarta los bytes que no se puedan decodificar).
# 4) Procesa el texto con el grafo y muestra los resultados.
# Ojo: tkinter necesita entorno gráfico; sin él, Tk() falla.
# ============================================================
if __name__ == "__main__":
    app = create_workflow()

    # Pequeña interfaz gráfica: selector de archivo
    Tk().withdraw()
    file_path = filedialog.askopenfilename(
        title="Selecciona un vídeo o transcripción",
        filetypes=[
            ("Vídeo/Audio", "*.mp4 *.mov *.m4a *.mp3 *.wav *.mkv *.webm"),
            ("Texto", "*.txt *.md")
        ]
    )

    if not file_path:
        print("No se seleccionó archivo.")
        raise SystemExit(0)

    ext = os.path.splitext(file_path)[1].lower()
    media_exts = {".mp4", ".mov", ".m4a", ".mp3", ".wav", ".mkv", ".webm"}

    if ext in media_exts:
        notes = transcribe_media_direct(file_path) 
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            notes = f.read()

    result = process_meeting_notes(notes, app)
    display_results(result, 1)

# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Anotar los nodos con "-> dict" (o sin anotación de retorno, como
#    en la documentación oficial) en lugar de "-> State": devuelven
#    actualizaciones parciales, no un State completo. No lo aplico.
#
# 2) Registrar también los pasos 4 y 5 en 'logs' (generate_minutes y
#    create_summary no escriben en el historial). No lo aplico.
#
# 3) Unificar los tipos: List[str] (typing) y list[str] (nativo)
#    conviven en el mismo State; basta con uno de los dos. No lo aplico.
#
# 4) Quitar la f del print(f"✓ Resumen creado"), que no tiene
#    variables. No lo aplico.
#
# 5) No procesar como notas el texto "Error: ..." que devuelve
#    transcribe_media_direct cuando falla. No lo aplico.
#
# 6) Comprobar en código los límites que pide el prompt (3-5 temas,
#    150 palabras de minuta, 30 del resumen). No lo aplico.
#
# 7) Corregir la contradicción del prompt de extract_actions ("una
#    acción por línea" y "separadas por |") y detectar "no se
#    identificaron" sin distinguir mayúsculas. No lo aplico.
#
# 8) Avisar con un mensaje claro si no hay entorno gráfico para
#    tkinter. No lo aplico.
#
# 9) Cargar el .env con load_dotenv(). YA APLICADO (regla de claves):
#    el original no lo llamaba.
#
# 10) Usar DeepSeek en lugar de OpenAI como modelo de chat.
#     APLICADO (MEJORA 1). La transcripción sigue en OpenAI (Whisper).
#
# Incoherencias comentarios/código: no hay comentarios incorrectos;
# la anotación "-> State" de los nodos no coincide con lo que
# devuelven (ver sugerencia 1).
