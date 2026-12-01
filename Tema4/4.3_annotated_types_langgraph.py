# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Este script procesa una reunión (notas de texto o grabación) con un
# grafo de LangGraph de cinco nodos: participantes, temas, acciones,
# minuta y resumen ejecutivo. Su novedad es la clave 'logs' del estado,
# que usa un REDUCER (ver BLOQUE 2) para ACUMULAR mensajes en lugar de
# sustituirlos.
#
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (annotated_types_langgraph.py) va marcado con "MEJORA n" y
# se resume en las SUGERENCIAS del final. El original no se modifica.
#
# - StateGraph, START, END (langgraph.graph): constructor del grafo y
#   nodos virtuales de entrada (START) y salida (END).
# - ChatOpenAI (paquete langchain-openai): modelo de chat de OpenAI.
#   MEJORA 1: su import queda COMENTADO (no se ejecuta); se sustituye por:
# - ChatDeepSeek (paquete langchain-deepseek): modelo de chat de DeepSeek
#   envuelto por LangChain. Se usa igual: .invoke(texto) devuelve un
#   mensaje cuyo contenido se lee con .content.
# - TypedDict, Annotated (typing):
#   * TypedDict: diccionario con claves y tipos fijos. Sirve para
#     declarar el esquema del estado.
#   * Annotated[tipo, extra]: un tipo con un dato extra pegado. LangGraph
#     lee ese dato extra como el reducer de la clave.
# - os: extensión del archivo elegido y comprobación de las claves.
# - Tk, filedialog, TclError (tkinter, biblioteca estándar): ventana del
#   sistema para elegir un archivo y el error que lanza tkinter si no
#   puede abrir ventanas.
# - openai: SDK oficial de OpenAI. Se usa directamente (sin LangChain)
#   para transcribir audio con Whisper. Se mantiene: DeepSeek no admite
#   entrada de audio, así que no hay sustituto (ver BLOQUE 10).
# - add (operator, biblioteca estándar): la función add(a, b) equivale a
#   a + b. Con listas, a + b es la CONCATENACIÓN: [1] + [2] -> [1, 2].
# - load_dotenv (paquete python-dotenv): carga las claves del archivo .env.
# ============================================================
from langgraph.graph import StateGraph, START, END
# from langchain_openai import ChatOpenAI
# Modelo de chat de DeepSeek en lugar de OpenAI (necesita DEEPSEEK_API_KEY en el .env).
# MEJORA 1: se usa DeepSeek en lugar de OpenAI para el modelo de chat.
from langchain_deepseek import ChatDeepSeek
# MEJORA 4: ya no se importa List; todas las listas usan el tipo nativo list[str].
from typing import TypedDict, Annotated
import os
# MEJORA 12: se importa también TclError para avisar si no hay entorno gráfico.
from tkinter import Tk, filedialog, TclError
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
# MEJORA 10: antes de crear el modelo se comprueba que DEEPSEEK_API_KEY
# existe. Sin ella, ChatDeepSeek fallaría con un ValidationError largo;
# así el mensaje dice exactamente qué falta. raise SystemExit("texto")
# imprime el texto y termina el programa.
#
# MEJORA 1: la línea de ChatOpenAI queda comentada y se crea un
# ChatDeepSeek con la misma temperatura, que comparten los cinco nodos:
# - model="deepseek-chat": nombre del modelo general de DeepSeek
#   (la documentación cita también "deepseek-reasoner", que no admite
#   llamada a herramientas ni salida estructurada).
# - temperature=0.3: temperatura de muestreo. Valores bajos dan
#   respuestas más deterministas; altos, más variadas.
#
# MEJORA 7: los límites que piden los prompts se guardan en constantes
# (en MAYÚSCULAS por convenio) para comprobarlos en los nodos.
# ============================================================
# Carga las claves del .env de la raíz del curso (debe ir antes de crear modelos).
# DEEPSEEK_API_KEY para el chat; OPENAI_API_KEY solo para transcribir audio con Whisper.
load_dotenv()

# Sin la clave de DeepSeek no se puede crear el modelo: se avisa con un mensaje claro.
if not os.environ.get("DEEPSEEK_API_KEY"):
    raise SystemExit("❌ Falta DEEPSEEK_API_KEY en el archivo .env de la raíz del curso.")

# Configuración
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
# MEJORA 1: modelo de DeepSeek; los nodos lo usan sin ningún otro cambio.
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# Límites que piden los prompts (se comprueban en el código).
MAX_TEMAS = 5
MAX_PALABRAS_MINUTA = 150
MAX_PALABRAS_RESUMEN = 30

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
#   minutes, summary): reducer por defecto = SUSTITUIR.
# - logs: Annotated[list[str], add] -> el reducer es operator.add, es
#   decir, estado['logs'] + lo_que_devuelve_el_nodo. Las listas se
#   CONCATENAN y el historial crece paso a paso:
#     []  + ["Paso 1 completado"]  -> ["Paso 1 completado"]
#     ["Paso 1 completado"] + ["Paso 2 completado"]
#         -> ["Paso 1 completado", "Paso 2 completado"]
#
# MEJORA 4: el original mezclaba List[str] (de typing) y list[str]
# (nativo). Significan lo mismo; ahora se usa solo list[str].
#
# Ojo: como el reducer suma listas, los nodos deben devolver 'logs' como
# LISTA (["Paso 1 completado"]), no como texto suelto. Con un str
# LangGraph lanza TypeError (comprobado al ejecutar).
# Ojo: sin el Annotated (logs: list[str]) cada nodo SUSTITUIRÍA el
# historial y al final solo quedaría el último mensaje (comprobado).
# ============================================================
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

# ============================================================
# BLOQUE 3 — FUNCIÓN AUXILIAR dividir_respuesta (MEJORA 5)
# ------------------------------------------------------------
# MEJORA 5: el original partía la respuesta del modelo solo por un
# separador (por ejemplo, response.content.split(',')). Si el modelo
# contestaba con una lista en varias líneas o con viñetas, todo quedaba
# en un único elemento. Esta función, usada por los tres extractores:
#   1) recorre la respuesta línea a línea (splitlines());
#   2) parte cada línea por el separador indicado;
#   3) quita espacios y viñetas iniciales (-, •, *);
#   4) descarta lo vacío y las líneas de título que acaban en ':'
#      (por ejemplo, "Participantes:").
# Ejemplos comprobados al ejecutar:
#   "Ana, Luis"                      -> ['Ana', 'Luis']
#   "Participantes:\n- Ana\n- Luis"  -> ['Ana', 'Luis']
# Ojo: sigue dependiendo de que el modelo respete el formato pedido;
# la solución completa sería la salida estructurada (ver SUGERENCIAS).
# ============================================================
# Parte la respuesta por el separador y por saltos de línea; quita viñetas y líneas de título ("...:").
def dividir_respuesta(texto: str, separador: str) -> list[str]:
    elementos = []
    for linea in texto.splitlines():
        for parte in linea.split(separador):
            parte = parte.strip().lstrip("-•*").strip()
            if parte and not parte.endswith(":"):
                elementos.append(parte)
    return elementos

# ============================================================
# BLOQUE 4 — NODO extract_participants
# ------------------------------------------------------------
# Patrón común de los tres nodos extractores (BLOQUES 4, 5 y 6):
#   1) construir un prompt con un f-string que incluye state['notes'];
#   2) llamar al modelo con llm.invoke(prompt);
#   3) partir el texto de la respuesta con dividir_respuesta (BLOQUE 3);
#   4) devolver SOLO las claves que rellena + un mensaje en 'logs'.
#
# MEJORA 2: los nodos se anotan con "-> dict" en lugar de "-> State":
# devuelven una actualización parcial (dos claves), no un State
# completo, y la anotación original era engañosa.
# ============================================================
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
    # MEJORA 5: antes, response.content.split(',') con strip().
    participants = dividir_respuesta(response.content, ',')

    print(f"✓ Participantes extraídos: {len(participants)} personas")

    return {
        'participants': participants,
        # Lista de un elemento: el reducer add la concatenará a state['logs'].
        'logs': ["Paso 1 completado"]
    }

# ============================================================
# BLOQUE 5 — NODO identify_topics
# ------------------------------------------------------------
# Mismo patrón que el BLOQUE 4, con punto y coma (;) como separador.
# MEJORA 7: el prompt pide 3-5 temas; el original aceptaba los que
# devolviera el modelo. Ahora se recorta a MAX_TEMAS con [:MAX_TEMAS]
# (la notación [:n] toma los n primeros elementos de una lista).
# ============================================================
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

# ============================================================
# BLOQUE 6 — NODO extract_actions (MEJORA 6)
# ------------------------------------------------------------
# Mismo patrón, con barra vertical (|) como separador.
#
# MEJORA 6, dos correcciones:
# - El prompt original decía "Una acción por línea, separadas por |",
#   una instrucción contradictoria. Ahora pide todas las acciones en
#   una línea separadas por |. (Aun así, dividir_respuesta también
#   parte por saltos de línea, por si el modelo usa una por línea.)
# - El original comprobaba "No se identificaron" in response.content:
#   distinguía mayúsculas y bastaba con que la frase apareciera en
#   CUALQUIER parte (por ejemplo, en "No se identificaron riesgos"
#   dentro de una acción) para perder todas las acciones. Ahora la
#   respuesta, sin comillas, sin punto final y en minúsculas, tiene que
#   ser EXACTAMENTE la frase acordada.
# ============================================================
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
    # MEJORA 6: se guarda la respuesta sin espacios al principio ni al final.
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

# ============================================================
# BLOQUE 7 — NODO generate_minutes
# ------------------------------------------------------------
# Usa lo que rellenaron los nodos anteriores (participants, topics,
# action_items) para pedir una minuta formal. Primero convierte las
# listas en texto:
# - ", ".join(lista)    -> "Ana, Luis"
# - "\n• ".join(lista)  -> un elemento por línea, precedido de •
#   (el primer • ya está escrito en el prompt).
#
# MEJORA 7: si la minuta pasa de MAX_PALABRAS_MINUTA palabras se muestra
# un aviso. No se recorta, porque cortar un texto formal a mitad de
# frase lo estropearía.
# MEJORA 3: este nodo y el siguiente ahora también escriben en 'logs'
# ("Paso 4 completado" y "Paso 5 completado"); en el original el
# historial solo tenía los pasos 1 a 3.
# ============================================================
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
        # MEJORA 3: el paso 4 también queda en el historial.
        'logs': ["Paso 4 completado"]
    }

# ============================================================
# BLOQUE 8 — NODO create_summary
# ------------------------------------------------------------
# Resumen ejecutivo a partir de un extracto del estado: los tres
# primeros participantes (con '...' si hay más), el primer tema (o
# 'General' si no hay temas) y el NÚMERO de acciones.
# MEJORA 7: aviso si el resumen pasa de MAX_PALABRAS_RESUMEN palabras.
# MEJORA 8: print("✓ Resumen creado") ya no lleva la f de f-string,
# porque no tiene variables (también en los títulos de display_results).
# MEJORA 3: escribe "Paso 5 completado" en 'logs'.
# ============================================================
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

# ============================================================
# BLOQUE 9 — CONSTRUCCIÓN DEL GRAFO
# ------------------------------------------------------------
# - StateGraph(State): constructor del grafo con el esquema del estado
#   (y, con él, sus reducers).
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
# BLOQUE 10 — TRANSCRIPCIÓN CON WHISPER (MEJORA 9)
# ------------------------------------------------------------
# Esta parte sigue usando OpenAI aunque el chat sea DeepSeek: la
# documentación de ChatDeepSeek indica que no admite entrada de audio.
# Si el archivo elegido es audio o vídeo, se transcribe con el modelo
# whisper-1 de OpenAI llamando al SDK openai directamente (no es
# LangChain). openai.OpenAI() necesita la clave OPENAI_API_KEY.
# Ojo: los parámetros de client.audio.transcriptions.create pertenecen
# a la API de OpenAI, no a LangChain; no se han contrastado aquí.
#
# MEJORA 9: en el original, si fallaba, la función devolvía el texto
# "Error: ..." y el programa lo procesaba como si fueran las notas:
# el modelo inventaba participantes y una minuta a partir del mensaje
# de error. Ahora devuelve None ("no hay resultado"), anotado como
# "-> str | None", y el programa principal se detiene (BLOQUE 12).
# ============================================================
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
        # MEJORA 9: None en lugar de f"Error: {str(e)}".
        return None

# ============================================================
# BLOQUE 11 — PROCESAR Y MOSTRAR
# ------------------------------------------------------------
# process_meeting_notes: arma el estado inicial con TODAS las claves
# (listas y textos vacíos) y ejecuta el grafo con app.invoke().
# El resultado es el estado final completo (un diccionario).
# 'logs' empieza como [] y el reducer le va añadiendo los mensajes.
#
# display_results: imprime cada parte del resultado y, al final, la
# lista 'logs' tal cual, para ver el historial acumulado por el reducer.
# Con las mejoras tiene cinco mensajes (salida con un modelo simulado):
#   ['Paso 1 completado', 'Paso 2 completado', 'Paso 3 completado',
#    'Paso 4 completado', 'Paso 5 completado']
# ============================================================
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

# ============================================================
# BLOQUE 12 — PROGRAMA PRINCIPAL
# ------------------------------------------------------------
# Solo se ejecuta al lanzar el script directamente (no al importarlo).
# 1) Compila el grafo.
# 2) Abre un diálogo para elegir un archivo; Tk().withdraw() oculta la
#    ventana principal vacía de tkinter. Si se cancela, file_path
#    queda vacío y el programa termina con SystemExit(0).
#    MEJORA 12: si no hay entorno gráfico, tkinter lanza TclError; se
#    captura y se muestra un mensaje claro en lugar de la traza.
# 3) Según la extensión: audio/vídeo -> transcripción (BLOQUE 10);
#    cualquier otro archivo -> se lee como texto UTF-8 (errors="ignore"
#    descarta los bytes que no se puedan decodificar).
#    MEJORA 10: antes de transcribir se comprueba OPENAI_API_KEY.
#    MEJORA 9: si la transcripción falla (None), el programa se detiene.
# 4) MEJORA 11: si no hay texto (archivo vacío), se avisa y se para sin
#    gastar llamadas al modelo. notes.strip() quita espacios y saltos
#    de línea: si no queda nada, el archivo estaba vacío.
# 5) Procesa el texto con el grafo y muestra los resultados.
# SystemExit(1) indica que el programa terminó por un error;
# SystemExit(0), que terminó sin error.
# ============================================================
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


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Usar DeepSeek en lugar de OpenAI como modelo de chat.
#    APLICADO (MEJORA 1). La transcripción sigue en OpenAI (Whisper).
#
# 2) Anotar los nodos con "-> dict". APLICADO (MEJORA 2).
#
# 3) Registrar también los pasos 4 y 5 en 'logs'. APLICADO (MEJORA 3).
#
# 4) Unificar List[str] y list[str]. APLICADO (MEJORA 4).
#
# 5) Partir las respuestas también por saltos de línea y quitar
#    viñetas. APLICADO (MEJORA 5).
#
# 6) Corregir la contradicción del prompt de extract_actions y detectar
#    "no hay acciones" solo cuando la respuesta es esa frase.
#    APLICADO (MEJORA 6).
#
# 7) Comprobar los límites de los prompts (máximo 5 temas; avisos de
#    150 y 30 palabras). APLICADO (MEJORA 7).
#
# 8) Quitar la f de los print sin variables. APLICADO (MEJORA 8).
#
# 9) No procesar como notas el error de la transcripción.
#    APLICADO (MEJORA 9).
#
# 10) Comprobar las claves con un mensaje claro (DeepSeek al arrancar,
#     OpenAI antes de transcribir). APLICADO (MEJORA 10).
#
# 11) No invocar el grafo con un texto vacío. APLICADO (MEJORA 11).
#
# 12) Mensaje claro si no hay entorno gráfico. APLICADO (MEJORA 12).
#
# 13) Cargar el .env con load_dotenv(). YA APLICADO (regla de claves).
#
# 14) Pedir al modelo una salida estructurada (with_structured_output)
#     en lugar de separadores, para no depender del formato del texto.
#     Cambiaría la estructura de los nodos y del tema. No lo aplico.
#
# 15) Los tres extractores solo leen 'notes' y podrían ejecutarse en
#     paralelo. Cambiaría el grafo secuencial del ejemplo. No lo aplico.
#
# Incoherencias comentarios/código: no quedan (la anotación "-> State"
# y la contradicción del prompt se corrigieron en las MEJORAS 2 y 6).
