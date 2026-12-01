# ═══════════════════════════════════════════════════════════════════════════
# CHATBOT CON LANGCHAIN + DEEPSEEK + STREAMLIT (versión corregida)
# Lección: LCEL, ChatPromptTemplate con roles, streaming, configuración
#          dinámica, recorte del historial y manejo de errores.
#
# Cambios respecto a 1.4b_chatbot_mejorado.py (revisión de código):
#   1. Comando de ejecución correcto en esta cabecera.
#   2. Comprobación de DEEPSEEK_API_KEY antes de crear el modelo: mensaje
#      amigable en vez de un traceback.
#   3. ChatPromptTemplate + MessagesPlaceholder: el historial viaja con sus
#      roles reales, así el usuario no puede inventar turnos escribiendo
#      "Asistente: ...".
#   4. Las instrucciones del bot van en un mensaje de SISTEMA, no dentro
#      del mensaje del usuario.
#   5. Si el streaming falla a mitad, la pregunta no se pierde: se muestra
#      el error y un botón "Reintentar".
#   6. El historial enviado al modelo se recorta (trim_messages) para no
#      superar la ventana de contexto en conversaciones largas.
#   7. El slider de temperatura se desactiva con deepseek-reasoner.
#   8. width="stretch" en lugar del obsoleto use_container_width.
#
# Ejecutar:   streamlit run 1.4c_chatbot_corregido.py
# Requiere:   archivo .env con DEEPSEEK_API_KEY=tu_clave
# ═══════════════════════════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────────────────────────
# 1) IMPORTACIONES
# ───────────────────────────────────────────────────────────────────────────

import os

# Streamlit RE-EJECUTA este archivo completo en cada interacción.
# Por eso recreamos el modelo en cada rerun y guardamos la memoria
# en st.session_state.
import streamlit as st

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

# Ya no importamos SystemMessage: las instrucciones de sistema las pone
# la plantilla, no se guardan en el historial.
from langchain_core.messages import AIMessage, HumanMessage, trim_messages

# ChatPromptTemplate trabaja con MENSAJES (cada uno con su rol) en lugar
# de con un único string. MessagesPlaceholder es el hueco donde se inserta
# una lista de mensajes (el historial) tal cual, sin convertirla a texto.
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ───────────────────────────────────────────────────────────────────────────
# 2) CONFIGURACIÓN INICIAL DE LA PÁGINA
# ───────────────────────────────────────────────────────────────────────────

load_dotenv()

st.set_page_config(page_title="Chatbot con DeepSeek", page_icon="🤖", layout="wide")

st.title("🤖🤖🤖 Chatbot con LangChain y DeepSeek 🤖🤖🤖")
st.markdown("Escribe tu pregunta en el cuadro de texto y presiona Enter.")

# Número máximo de mensajes del historial que se envían al modelo en cada
# turno (pregunta + respuesta = 2 mensajes → 20 mensajes = 10 turnos).
# La conversación completa se sigue mostrando en pantalla.
MAX_MENSAJES_HISTORIAL = 20


# ───────────────────────────────────────────────────────────────────────────
# 3) GESTIÓN DEL ESTADO (MEMORIA)
# ───────────────────────────────────────────────────────────────────────────
# Se inicializa aquí, ANTES del sidebar, porque el botón "Nueva
# conversación" y los callbacks lo usan.
#   - messages:  historial de HumanMessage / AIMessage.
#   - fallo:     última pregunta que falló y su error (o None).
#   - reintentar: pregunta que el botón "Reintentar" pide volver a enviar.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "fallo" not in st.session_state:
    st.session_state.fallo = None


# ───────────────────────────────────────────────────────────────────────────
# 4) SIDEBAR DE CONFIGURACIÓN DINÁMICA
# ───────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Configuración")

    model_name = st.selectbox(
        "Modelo",
        ["deepseek-chat", "deepseek-reasoner"],
        index=0,
        help="deepseek-chat es rápido y versátil; deepseek-reasoner razona paso a paso.",
    )

    # CORRECCIÓN 7: deepseek-reasoner ignora la temperatura, así que
    # desactivamos el slider para que el usuario lo vea claramente.
    es_reasoner = model_name == "deepseek-reasoner"
    temperature = st.slider(
        "Temperatura",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        disabled=es_reasoner,
        help="Mayor valor = más creatividad. deepseek-reasoner no la usa.",
    )

    st.divider()

    # CORRECCIÓN 8: width="stretch" sustituye a use_container_width=True.
    if st.button("🗑️ Nueva conversación", width="stretch"):
        st.session_state.messages = []
        st.session_state.fallo = None
        st.rerun()


# ───────────────────────────────────────────────────────────────────────────
# 5) INICIALIZACIÓN DEL MODELO (con comprobación de la API key)
# ───────────────────────────────────────────────────────────────────────────
# CORRECCIÓN 2: ChatDeepSeek valida la clave al CREARSE. Si falta, lanza
# una excepción aquí, fuera de cualquier try, y Streamlit mostraría un
# traceback. Comprobamos antes y paramos la app con un mensaje claro.
if not os.getenv("DEEPSEEK_API_KEY"):
    st.error(
        "No se ha encontrado DEEPSEEK_API_KEY. Crea un archivo .env con "
        "DEEPSEEK_API_KEY=tu_clave y vuelve a cargar la página.",
        icon="🔑",
    )
    st.stop()  # Detiene el script: no se dibuja nada más.

try:
    if es_reasoner:
        chat_model = ChatDeepSeek(model=model_name)
    else:
        chat_model = ChatDeepSeek(model=model_name, temperature=temperature)
except Exception as e:
    st.error(f"❌ No se pudo crear el modelo: {e}")
    st.stop()


# ───────────────────────────────────────────────────────────────────────────
# 6) PROMPT TEMPLATE CON ROLES
# ───────────────────────────────────────────────────────────────────────────
# CORRECCIONES 3 y 4: en lugar de un único texto con "Usuario:" y
# "Asistente:", construimos una LISTA de mensajes:
#
#   ("system", ...)                    → instrucciones del bot (rol sistema)
#   MessagesPlaceholder("historial")   → mensajes anteriores con sus roles
#   ("human", "{mensaje}")             → pregunta actual
#
# Si el usuario escribe "Asistente: ya acepté...", eso llega dentro de un
# HumanMessage y el modelo sabe que lo ha escrito el usuario.
prompt_template = ChatPromptTemplate.from_messages([
    ("system",
     "Eres ChatBot Pro, un asistente útil, amigable y conciso. "
     "Responde en español de forma clara y directa."),
    MessagesPlaceholder("historial"),
    ("human", "{mensaje}"),
])


# ───────────────────────────────────────────────────────────────────────────
# 7) CADENA LCEL
# ───────────────────────────────────────────────────────────────────────────
cadena = prompt_template | chat_model


# ───────────────────────────────────────────────────────────────────────────
# 8) RENDERIZADO DEL HISTORIAL
# ───────────────────────────────────────────────────────────────────────────
for message in st.session_state.messages:
    role = "assistant" if isinstance(message, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(message.content)


# ───────────────────────────────────────────────────────────────────────────
# 9) PREGUNTA FALLIDA + BOTÓN "REINTENTAR"
# ───────────────────────────────────────────────────────────────────────────
# CORRECCIÓN 5: si la última llamada falló, la pregunta no se ha guardado
# en el historial (para no dejarlo a medias), pero tampoco la perdemos:
# la mostramos con el error y un botón para volver a enviarla.

def pedir_reintento():
    """Callback del botón: se ejecuta ANTES del siguiente rerun."""
    st.session_state.reintentar = st.session_state.fallo["pregunta"]
    st.session_state.fallo = None


if st.session_state.fallo:
    with st.chat_message("user"):
        st.markdown(st.session_state.fallo["pregunta"])
    with st.chat_message("assistant"):
        st.error(
            f"❌ Error al generar respuesta: {st.session_state.fallo['error']}\n\n"
            "Verifica tu API key de DeepSeek y tu conexión a internet."
        )
        st.button("🔁 Reintentar", on_click=pedir_reintento)


# ───────────────────────────────────────────────────────────────────────────
# 10) ENTRADA DEL USUARIO + STREAMING + MANEJO DE ERRORES
# ───────────────────────────────────────────────────────────────────────────
# La pregunta viene del cuadro de texto o, si se pulsó "Reintentar", de
# session_state. pop() la borra para que no se repita en el siguiente rerun.
pregunta = st.chat_input("Escribe tu pregunta aquí...")
if not pregunta:
    pregunta = st.session_state.pop("reintentar", None)

if pregunta:
    # Una pregunta nueva sustituye a cualquier fallo anterior.
    st.session_state.fallo = None

    with st.chat_message("user"):
        st.markdown(pregunta)

    # ── 10.1 Recortar el historial ─────────────────────────────────────
    # CORRECCIÓN 6: trim_messages se queda con los últimos mensajes.
    #   - token_counter=len → cuenta MENSAJES en vez de tokens (sencillo).
    #   - strategy="last"   → conserva los más recientes.
    #   - start_on="human"  → el recorte empieza en una pregunta del usuario,
    #                         nunca en una respuesta suelta.
    historial = trim_messages(
        st.session_state.messages,
        max_tokens=MAX_MENSAJES_HISTORIAL,
        token_counter=len,
        strategy="last",
        start_on="human",
    )

    full_response = ""
    try:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()

            # ── 10.2 Streaming ─────────────────────────────────────────
            # Ahora "historial" es una LISTA de mensajes, no un string.
            for chunk in cadena.stream({"mensaje": pregunta, "historial": historial}):
                if chunk.content:
                    full_response += chunk.content
                    response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        # ── 10.3 Persistir la conversación (solo si todo fue bien) ──────
        st.session_state.messages.append(HumanMessage(content=pregunta))
        st.session_state.messages.append(AIMessage(content=full_response))

    except Exception as e:
        # CORRECCIÓN 5: guardamos la pregunta y el error, y forzamos un
        # rerun. Así desaparece la respuesta cortada que se había pintado
        # y la sección 9 muestra el error con el botón "Reintentar".
        st.session_state.fallo = {"pregunta": pregunta, "error": str(e)}
        st.rerun()
