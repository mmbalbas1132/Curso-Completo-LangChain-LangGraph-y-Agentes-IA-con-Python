# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Versión comentada de app.py (proyecto helpdesk_system, Tema 4).
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (app.py) va marcado con "MEJORA n" y se resume en las
# SUGERENCIAS del final. El original no se modifica.
#
# Esta es la APLICACIÓN WEB (Streamlit) del helpdesk y el punto de
# entrada del proyecto. Se lanza con:
#   streamlit run Tema4/helpdesk_system/1.5_app_limpio.py
# Streamlit vuelve a ejecutar el script entero en cada interacción;
# lo que debe conservarse entre ejecuciones va en st.session_state.
#
# - streamlit (st): interfaz web.
# - uuid: identificadores aleatorios para los tickets.
# - crear_helpdesk, HelpdeskState: el grafo compilado y su estado (1.4).
# - DocumentProcessor: preparación de la base vectorial (1.2).
# - datetime: hora de creación del ticket.
# - os: lectura de variables de entorno (MEJORA 2).
#
# MEJORA 1: "import modulos_limpios" hace que graph y setup_rag sean
# las versiones _limpio (ver modulos_limpios.py).
# Claves: este punto de entrada no llama a load_dotenv() porque
# setup_rag ya lo hace al importarse (regla de claves del curso).
# ============================================================
import streamlit as st
import uuid
# Registra graph y setup_rag -> versiones _limpio (ver modulos_limpios.py).
import modulos_limpios
from graph import crear_helpdesk, HelpdeskState
# Al importarse, setup_rag carga el .env (load_dotenv): aquí no hace falta repetirlo.
from setup_rag import DocumentProcessor
from datetime import datetime
import os

# Configuración de página
# Título, icono y diseño ancho de la página.
st.set_page_config(
    page_title="Helpdesk 2.0 con RAG",
    page_icon="🎧",
    layout="wide"
)

# Claves necesarias: OpenAI para los embeddings y DeepSeek para el chat. Sin ellas se para con un aviso.
# MEJORA 2: sin estas claves, crear_helpdesk() fallaba con un error
# largo de Python. Ahora se muestra qué falta y st.stop() detiene el
# script en este punto (comprobado: sin DEEPSEEK_API_KEY se ve el aviso
# y nada más).
claves_faltan = [clave for clave in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY") if not os.environ.get(clave)]
if claves_faltan:
    st.error(f"❌ Faltan claves en el archivo .env de la raíz del curso: {', '.join(claves_faltan)}")
    st.stop()

# ============================================================
# BLOQUE 1 — ESTADO DE LA SESIÓN Y FUNCIONES AUXILIARES
# ------------------------------------------------------------
# El helpdesk compilado y los tickets se guardan en st.session_state
# para que sobrevivan a cada re-ejecución del script.
# - verificar_rag_setup: True si existe chroma_db.
# - configurar_rag: (re)construye la base.
#   MEJORA 3: el original no capturaba errores y, tras reconstruir, el
#   helpdesk seguía usando la base anterior (ya inválida). Ahora se
#   muestra el error y se recrea el helpdesk. Junto con la MEJORA 5 de
#   setup_rag, "Reconfigurar RAG" funciona con la app abierta
#   (comprobado).
# - crear_ticket_id: "TK-" + 6 caracteres hexadecimales en mayúsculas.
# ============================================================
# Inicializar sesión
if "helpdesk" not in st.session_state:
    st.session_state.helpdesk = crear_helpdesk()
    st.session_state.tickets = {}

def verificar_rag_setup():
    """Verifica si el sistema RAG está configurado."""
    processor = DocumentProcessor()
    return processor.chroma_path.exists()

def configurar_rag():
    """Configura el sistema RAG."""
    with st.spinner("🔧 Configurando sistema RAG..."):
        try:
            processor = DocumentProcessor()
            vectorstore = processor.setup_rag_system(force_rebuild=True)
        except Exception as e:
            st.error(f"❌ Error configurando RAG: {str(e)}")
            return False
        if vectorstore is None:
            return False
        # Se recrea el helpdesk para que su RAG use la base recién construida (la instancia anterior queda inválida).
        st.session_state.helpdesk = crear_helpdesk()
        return True

def crear_ticket_id():
    """Genera un ID único para el ticket."""
    return f"TK-{uuid.uuid4().hex[:6].upper()}"

# ============================================================
# BLOQUE 2 — PROCESAR UNA CONSULTA NUEVA
# ------------------------------------------------------------
# 1) Crea el estado inicial. MEJORA 4: incluye contexto_rag, que el
#    original omitía aunque forma parte de HelpdeskState.
# 2) Ejecuta el grafo con stream(..., stream_mode="updates"): tras cada
#    paso llega {nombre_del_nodo: lo_que_devolvió}; se recogen los
#    mensajes de "historial" para mostrarlos.
# 3) get_state(config).values: el estado guardado del ticket.
# ============================================================
def procesar_consulta(consulta: str, ticket_id: str):
    """Procesa una consulta nueva."""
    estado_inicial = HelpdeskState(
        consulta=consulta,
        categoria="",
        respuesta_rag=None,
        confianza=0.0,
        fuentes=[],
        contexto_rag=None,
        requiere_humano=False,
        respuesta_humano=None,
        respuesta_final=None,
        historial=[]
    )

    # thread_id = id del ticket: el checkpointer guarda el estado de cada ticket por separado.
    config = {"configurable": {"thread_id": ticket_id}}

    # Procesar con streaming
    historial_procesamiento = []

    try:
        # stream_mode="updates": cada chunk es {nodo: lo que devolvió ese nodo}.
        for chunk in st.session_state.helpdesk.stream(
            estado_inicial,
            config=config,
            stream_mode="updates"
        ):
            for nodo, salida in chunk.items():
                if "historial" in salida and salida["historial"]:
                    historial_procesamiento.extend(salida["historial"])

        # Obtener estado final
        estado_final = st.session_state.helpdesk.get_state(config)

        return estado_final.values, historial_procesamiento, config

    except Exception as e:
        st.error(f"Error procesando consulta: {str(e)}")
        return None, [], None

# ============================================================
# BLOQUE 3 — CONTINUAR UN TICKET ESCALADO (MEJORA 5)
# ------------------------------------------------------------
# MEJORA 5: el original repetía este código en los botones "Enviar
# Respuesta" y "Usar RAG", sin capturar errores. Ahora es una función:
# 1) update_state(config, {"respuesta_humano": ...}) guarda la
#    respuesta en el checkpoint del ticket;
# 2) stream(None, config): entrada None = reanudar desde el último
#    checkpoint; se ejecuta procesar_humano (ver 1.4, BLOQUE 7);
# 3) se guarda el estado final en el ticket.
# Devuelve True si todo fue bien; si falla, muestra el error.
# ============================================================
def continuar_ticket(ticket_data: dict, respuesta: str) -> bool:
    """Guarda la respuesta del agente en el estado del ticket y reanuda el grafo."""
    config = ticket_data['config']
    try:
        # Actualizar estado con respuesta humana
        st.session_state.helpdesk.update_state(config, {"respuesta_humano": respuesta})

        # Continuar procesamiento (entrada None = reanudar desde el último checkpoint)
        for chunk in st.session_state.helpdesk.stream(None, config=config, stream_mode="updates"):
            for nodo, salida in chunk.items():
                if "historial" in salida and salida["historial"]:
                    ticket_data['historial'].extend(salida["historial"])

        # Actualizar estado final
        ticket_data['resultado'] = st.session_state.helpdesk.get_state(config).values
        return True
    except Exception as e:
        st.error(f"Error procesando la respuesta: {str(e)}")
        return False

# ============================================================
# BLOQUE 4 — APLICACIÓN PRINCIPAL: BARRA LATERAL
# ------------------------------------------------------------
# La barra lateral muestra el estado del RAG y los botones de
# configuración.
# MEJORA 7: la lista "Flujo del Sistema" del original ponía la
# clasificación ANTES de la búsqueda RAG; el grafo hace lo contrario.
# MEJORA 8: "Reconfigurar RAG" no avisaba si fallaba; ahora sí.
# ============================================================
def main():
    """Aplicación principal."""
    st.title("🎧 Helpdesk 2.0 con RAG + ChromaDB")
    st.markdown("*Sistema inteligente con LangGraph y búsqueda vectorial*")

    # Verificar configuración RAG
    rag_configurado = verificar_rag_setup()

    # Sidebar con información y configuración
    with st.sidebar:
        st.header("📊 Panel de Control")
        st.metric("Tickets Activos", len(st.session_state.tickets))

        # Estado del sistema RAG
        st.subheader("🔍 Estado RAG")
        if rag_configurado:
            st.success("✅ ChromaDB configurado")
        else:
            st.warning("⚠️ RAG no configurado")
            if st.button("🚀 Configurar RAG"):
                if configurar_rag():
                    st.success("✅ RAG configurado exitosamente")
                    st.rerun()
                else:
                    st.error("❌ Error configurando RAG")

        # Orden real del grafo: primero la búsqueda RAG y después la clasificación.
        st.subheader("🔄 Flujo del Sistema")
        st.text("""
1. 📝 Usuario envía consulta
2. 🔍 Búsqueda vectorial RAG
3. 📊 Evaluación de confianza
4. 🤖 Clasificación automática
5. 👨‍💼 Escalado si es necesario
6. ✅ Respuesta final
        """)

        st.subheader("⚙️ Configuración")
        if st.button("🔄 Reconfigurar RAG"):
            if configurar_rag():
                st.success("✅ RAG reconfigurado")
                st.rerun()
            else:
                st.error("❌ Error reconfigurando RAG")

        if st.button("🗑️ Limpiar Tickets"):
            st.session_state.tickets = {}
            st.rerun()

    if not rag_configurado:
        st.warning("⚠️ El sistema RAG no está configurado. Usa el botón en la barra lateral para configurarlo.")
        return

# ============================================================
# BLOQUE 5 — NUEVA CONSULTA
# ------------------------------------------------------------
# Dos columnas. En la izquierda, botones de ejemplo (rellenan el
# formulario) y el formulario: al enviarlo se crea el ticket, se
# procesa con el grafo y se guarda en st.session_state.tickets;
# st.rerun() vuelve a dibujar la página con el ticket nuevo.
# ============================================================
    # Área principal
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📝 Nueva Consulta")

        # Ejemplos de consultas
        with st.expander("💡 Ejemplos de consultas"):
            ejemplos = [
                "No puedo resetear mi contraseña",
                "Error 500 en la aplicación",
                "¿Cómo cancelo mi suscripción?",
                "La aplicación va muy lenta",
                "Problemas con la facturación"
            ]
            for ejemplo in ejemplos:
                if st.button(f"📋 {ejemplo}", key=f"ej_{ejemplo}"):
                    st.session_state.consulta_ejemplo = ejemplo

        with st.form("nueva_consulta"):
            usuario = st.text_input("👤 Usuario", placeholder="tu@email.com")

            consulta_inicial = st.session_state.get("consulta_ejemplo", "")
            consulta = st.text_area(
                "💬 Descripción del problema",
                value=consulta_inicial,
                placeholder="Describe tu consulta o problema aquí...",
                height=100
            )

            submitted = st.form_submit_button("🚀 Enviar Consulta")

            if submitted and consulta.strip():
                # Limpiar ejemplo usado
                if "consulta_ejemplo" in st.session_state:
                    del st.session_state.consulta_ejemplo

                ticket_id = crear_ticket_id()

                with st.spinner("🔄 Procesando consulta..."):
                    resultado, historial, config = procesar_consulta(consulta, ticket_id)

                if resultado:
                    # Guardar ticket
                    st.session_state.tickets[ticket_id] = {
                        "usuario": usuario,
                        "consulta": consulta,
                        "resultado": resultado,
                        "historial": historial,
                        "config": config,
                        "timestamp": datetime.now().strftime("%H:%M:%S")
                    }

                    st.success(f"✅ Ticket {ticket_id} creado")
                    st.rerun()

# ============================================================
# BLOQUE 6 — TICKETS: RESULTADOS E INTERVENCIÓN HUMANA
# ------------------------------------------------------------
# Para cada ticket, del más nuevo al más antiguo: consulta, pasos del
# historial, categoría, confianza, fuentes y:
# - si requiere humano y no tiene respuesta final: cuadro para el
#   agente y botones "Enviar Respuesta" y "Usar RAG";
# - si ya tiene respuesta final: la respuesta y sus métricas.
# MEJORA 9: se elimina progress_color, una variable que el original
# calculaba y nunca usaba.
# MEJORA 10: "..." solo si la consulta se recorta (el original lo
# añadía siempre).
# MEJORA 6: "Usar RAG" solo envía la respuesta del RAG si hubo fuentes.
# Sin fuentes, respuesta_rag es un aviso ("No encontré...") o un error
# ("Error interno..."), y el original lo enviaba al usuario como
# respuesta final. Con texto vacío, además, el grafo no avanzaba.
# Comprobado: en un ticket escalado sin fuentes aparece el aviso y el
# ticket sigue pendiente.
# MEJORA 11: los botones no llevan f-strings sin variables.
# ============================================================
    with col2:
        st.subheader("🎫 Tickets Recientes")

        if not st.session_state.tickets:
            st.info("No hay tickets activos")
        else:
            for ticket_id, ticket_data in reversed(list(st.session_state.tickets.items())):
                with st.expander(f"🎫 {ticket_id} - {ticket_data['timestamp']}", expanded=True):
                    st.markdown(f"**👤 Usuario:** {ticket_data['usuario']}")
                    # Puntos suspensivos solo si la consulta se ha recortado.
                    consulta_ticket = ticket_data['consulta']
                    resumen_consulta = consulta_ticket[:100] + ("..." if len(consulta_ticket) > 100 else "")
                    st.markdown(f"**💬 Consulta:** {resumen_consulta}")

                    resultado = ticket_data['resultado']

                    # Mostrar progreso del procesamiento
                    st.subheader("🔄 Procesamiento:")
                    for paso in ticket_data['historial']:
                        st.text(paso)

                    # Información de categorización
                    if resultado.get('categoria'):
                        st.markdown(f"**📂 Categoría:** {resultado['categoria']}")

                    # Información del RAG
                    if resultado.get('confianza', 0) > 0:
                        confidence = resultado['confianza']
                        st.markdown(f"**🎯 Confianza RAG:** {confidence:.2f}")

                        # Barra de progreso visual
                        st.progress(confidence)

                        # Mostrar fuentes consultadas
                        if resultado.get('fuentes'):
                            st.markdown(f"**📚 Fuentes:** {', '.join(resultado['fuentes'])}")

                    # Human-in-the-loop
                    if resultado.get('requiere_humano') and not resultado.get('respuesta_final'):
                        st.warning("👨‍💼 Requiere intervención humana")

                        # Mostrar contexto para el agente
                        if resultado.get('respuesta_rag'):
                            with st.expander("📋 Contexto para el agente"):
                                st.text(resultado['respuesta_rag'])

                        respuesta_humano = st.text_area(
                            "✍️ Respuesta del agente:",
                            key=f"respuesta_{ticket_id}",
                            height=100,
                            placeholder="Escribe la respuesta para el usuario..."
                        )

                        col_btn1, col_btn2 = st.columns(2)

                        with col_btn1:
                            if st.button("💾 Enviar Respuesta", key=f"btn_{ticket_id}"):
                                if respuesta_humano.strip():
                                    if continuar_ticket(ticket_data, respuesta_humano):
                                        st.success("✅ Respuesta procesada")
                                        st.rerun()
                                else:
                                    st.warning("⚠️ Escribe una respuesta antes de enviar")

                        with col_btn2:
                            if st.button("🔄 Usar RAG", key=f"rag_{ticket_id}"):
                                # Usar la respuesta RAG como base
                                respuesta_rag = resultado.get('respuesta_rag') or ''
                                # Sin fuentes, respuesta_rag es un aviso o un error, no una respuesta: no se envía al usuario.
                                if not resultado.get('fuentes') or not respuesta_rag.strip():
                                    st.warning("⚠️ No hay una respuesta RAG basada en la base de conocimiento")
                                elif continuar_ticket(ticket_data, respuesta_rag):
                                    st.success("✅ Respuesta RAG aplicada")
                                    st.rerun()

                    # Respuesta final
                    elif resultado.get('respuesta_final'):
                        st.success("✅ Ticket Resuelto")
                        st.markdown("**💬 Respuesta:**")

                        # Formatear respuesta con fuentes
                        respuesta = resultado['respuesta_final']
                        st.info(respuesta)

                        # Métricas de resolución
                        col_m1, col_m2, col_m3 = st.columns(3)
                        with col_m1:
                            st.metric("🎯 Confianza", f"{resultado.get('confianza', 0):.2f}")
                        with col_m2:
                            st.metric("🔍 Fuentes", len(resultado.get('fuentes', [])))
                        with col_m3:
                            resolucion = "RAG" if not resultado.get('requiere_humano') else "Humano"
                            st.metric("🤖 Resuelto por", resolucion)

# ============================================================
# BLOQUE 7 — ESTADÍSTICAS Y PIE
# ------------------------------------------------------------
# Cuenta tickets resueltos por RAG, por humano y pendientes.
# unsafe_allow_html=True permite el HTML del pie (texto fijo).
# ============================================================
    # Footer con estadísticas
    st.markdown("---")
    if st.session_state.tickets:
        # Calcular estadísticas
        total_tickets = len(st.session_state.tickets)
        resueltos_rag = sum(1 for t in st.session_state.tickets.values()
                           if t['resultado'].get('respuesta_final') and not t['resultado'].get('requiere_humano'))
        resueltos_humano = sum(1 for t in st.session_state.tickets.values()
                              if t['resultado'].get('respuesta_final') and t['resultado'].get('requiere_humano'))
        pendientes = total_tickets - resueltos_rag - resueltos_humano

        col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
        with col_stat1:
            st.metric("📊 Total Tickets", total_tickets)
        with col_stat2:
            st.metric("🤖 Resueltos por RAG", resueltos_rag)
        with col_stat3:
            st.metric("👨‍💼 Resueltos por Humano", resueltos_humano)
        with col_stat4:
            st.metric("⏳ Pendientes", pendientes)

    st.markdown(
        """
        <div style='text-align: center'>
            <small>🚀 Powered by LangGraph | 🔍 ChromaDB | 🔄 Streaming | 💾 Checkpointing | 👨‍💼 Human-in-the-Loop</small>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Importar las versiones _limpio con modulos_limpios.
#    APLICADO (MEJORA 1).
#
# 2) Comprobar las claves al arrancar. APLICADO (MEJORA 2).
#
# 3) Capturar errores al configurar el RAG y recrear el helpdesk.
#    APLICADO (MEJORA 3).
#
# 4) Estado inicial completo (contexto_rag). APLICADO (MEJORA 4).
#
# 5) Función continuar_ticket con manejo de errores.
#    APLICADO (MEJORA 5).
#
# 6) "Usar RAG" solo con fuentes. APLICADO (MEJORA 6).
#
# 7) Orden correcto en "Flujo del Sistema". APLICADO (MEJORA 7).
#
# 8) Avisar si falla "Reconfigurar RAG". APLICADO (MEJORA 8).
#
# 9) Quitar la variable sin usar progress_color. APLICADO (MEJORA 9).
#
# 10) "..." solo al recortar. APLICADO (MEJORA 10).
#
# 11) Quitar f-strings sin variables. APLICADO (MEJORA 11).
#
# 12) El usuario (un correo) se pinta con st.markdown: un texto con
#     símbolos de Markdown cambiaría el formato. Usar st.text o escapar.
#     No lo aplico.
#
# 13) "Tickets Activos" cuenta todos los tickets, no solo los
#     pendientes. No lo aplico.
#
# 14) Los mensajes st.success(...) justo antes de st.rerun() apenas se
#     ven, porque la página se vuelve a dibujar. No lo aplico.
#
# Incoherencias comentarios/código: el texto "Flujo del Sistema" no
# coincidía con el grafo (corregido, MEJORA 7).
