# 1.5 Aplicación web del helpdesk con Streamlit (`app.py`)

> **Cómo usar este texto.** Léelo en orden: *Antes de empezar*, *Tutorial* y, cuando lo necesites, *Guía práctica*, *Referencia* y *Explicación*. Al final hay una *Autoevaluación* con respuestas.
>
> **Procede de:** `Tema4/helpdesk_system/app.py` (original, sin numerar; orden de estudio asignado: 1.5). Versiones generadas: `Tema4/helpdesk_system/1.5_app.py` (comentada) y `Tema4/helpdesk_system/1.5_app_limpio.py` (limpia). El original no se ha modificado.
>
> **Versión mejorada.** A petición del usuario (revisión de código y uso de DeepSeek), las versiones generadas incorporan 11 mejoras (`MEJORA 1` a `MEJORA 11`). Ver *Explicación → Cambios respecto al original*. Es el punto de entrada, pero no lleva `load_dotenv()`: el `.env` lo carga `setup_rag` (1.2) al importarse (regla de claves del curso).
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del archivo y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas. Streamlit no forma parte de LangChain: sus funciones se describen por su uso en el archivo y por las pruebas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con las versiones indicadas en el documento 1.1 (streamlit 1.67.0, langgraph 1.2.24, Python 3.14.4, entre otras).
>
> **Sobre las ejecuciones.** La app se ha probado sin navegador con `streamlit.testing.v1.AppTest`, con **modelos y embeddings simulados**, sobre copias de los datos en una carpeta temporal: tickets automáticos y escalados, «Enviar Respuesta», «Usar RAG», «Reconfigurar RAG» y falta de claves. También se ha hecho un **arranque real**, con `ChatDeepSeek`, `OpenAIEmbeddings` y una copia de `chroma_db`, sin enviar consultas, así que no hubo llamadas a la API.

---

## Antes de empezar

### Qué vas a aprender

- Cómo una app de Streamlit usa un grafo de LangGraph con checkpointer.
- Cómo se guarda información entre las re-ejecuciones de Streamlit (`st.session_state`).
- Cómo se muestra el progreso de un grafo con `stream_mode="updates"`.
- Cómo interviene un agente humano en un ticket escalado.

### Qué necesitas

- `streamlit` y el resto de paquetes del proyecto (en `requirements.txt`; `streamlit` no estaba listado y se ha añadido).
- `OPENAI_API_KEY` y `DEEPSEEK_API_KEY` en el `.env` de la raíz.
- Los documentos 1.1 a 1.4.

### Mapa del tema

```text
Tema4/helpdesk_system/
├── 1.1 config        → constantes y rutas
├── 1.2 setup_rag     → crea chroma_db (DocumentProcessor)
├── 1.3 rag_system    → motor RAG
├── 1.4 graph         → grafo LangGraph (crear_helpdesk)
└── 1.5 app           → aplicación Streamlit                    ← ESTE DOCUMENTO
```

### Glosario

| Término | Definición |
|---|---|
| **Streamlit** | Biblioteca para crear aplicaciones web en Python. Vuelve a ejecutar el script entero en cada interacción ⚠️. |
| **`st.session_state`** | Diccionario que se conserva entre re-ejecuciones de la misma sesión ⚠️. |
| **`st.rerun()`** | Fuerza una nueva ejecución del script para redibujar la página ⚠️. |
| **`st.stop()`** | Detiene la ejecución del script en ese punto ✅. |
| **Ticket** | Consulta de un usuario con su id (`TK-XXXXXX`), su estado y su historial. |
| **`stream_mode="updates"`** | Modo de streaming de LangGraph que emite, tras cada paso, `{nombre_del_nodo: actualización}`. |
| **Human-in-the-loop** | Una persona completa el ticket escalado. |

---

## Tutorial

### Preparación

```bash
streamlit run Tema4/helpdesk_system/1.5_app_limpio.py
```

Streamlit añade la carpeta del script a la ruta de importación (`sys.path`), así que `import modulos_limpios` funciona desde cualquier carpeta. Se ha comprobado leyendo el código instalado (`streamlit/web/bootstrap.py`) y con las pruebas `AppTest`, lanzadas desde fuera del proyecto ✅.

---

### Lección 1 — Imports, página y claves (MEJORAS 1 y 2)

```python
import streamlit as st
import uuid
# Registra graph y setup_rag -> versiones _limpio (ver modulos_limpios.py).
import modulos_limpios
from graph import crear_helpdesk, HelpdeskState
# Al importarse, setup_rag carga el .env (load_dotenv): aquí no hace falta repetirlo.
from setup_rag import DocumentProcessor
from datetime import datetime
import os
```

```python
# Claves necesarias: OpenAI para los embeddings y DeepSeek para el chat. Sin ellas se para con un aviso.
claves_faltan = [clave for clave in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY") if not os.environ.get(clave)]
if claves_faltan:
    st.error(f"❌ Faltan claves en el archivo .env de la raíz del curso: {', '.join(claves_faltan)}")
    st.stop()
```

- **MEJORA 1.** `import modulos_limpios` hace que `graph` y `setup_rag` sean las versiones `_limpio` (ver 1.2).
- **MEJORA 2.** Sin claves, el original fallaba al crear el helpdesk con un error largo de Python. Ahora se muestra qué clave falta y se detiene ✅: sin `DEEPSEEK_API_KEY` aparece el aviso y nada más.
- El original importaba `os` sin usarlo; ahora se usa para comprobar las claves.

---

### Lección 2 — Sesión y configuración del RAG (MEJORA 3)

```python
# Inicializar sesión
if "helpdesk" not in st.session_state:
    st.session_state.helpdesk = crear_helpdesk()
    st.session_state.tickets = {}
```

El grafo compilado y los tickets se guardan en `st.session_state` para no recrearlos en cada interacción.

```python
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
```

**MEJORA 3.** El original no capturaba errores y, tras reconstruir, el helpdesk seguía usando la base anterior. Junto con la MEJORA 5 de 1.2, «Reconfigurar RAG» funciona con la app abierta ✅: sin errores, con el helpdesk recreado, y una consulta posterior se resuelve. Con el original, reconstruir con la base abierta fallaba con `attempt to write a readonly database` ✅ (ver 1.2).

`DocumentProcessor()` sin argumentos usa ahora las rutas de `config` (MEJORA 3 de 1.2). Con el original, eran relativas a la carpeta desde la que se lanzaba Streamlit.

---

### Lección 3 — Procesar una consulta (MEJORA 4)

```python
    # thread_id = id del ticket: el checkpointer guarda el estado de cada ticket por separado.
    config = {"configurable": {"thread_id": ticket_id}}
```

```python
        # stream_mode="updates": cada chunk es {nodo: lo que devolvió ese nodo}.
        for chunk in st.session_state.helpdesk.stream(
            estado_inicial, 
            config=config, 
            stream_mode="updates"
        ):
            for nodo, salida in chunk.items():
                if "historial" in salida and salida["historial"]:
                    historial_procesamiento.extend(salida["historial"])
```

- La documentación oficial de streaming: `updates` emite *«the updates to the state after each step of the graph»*, con el nombre del nodo y su actualización.
- Después, `get_state(config).values` devuelve el estado guardado del ticket.
- **MEJORA 4.** El estado inicial incluye `contexto_rag=None`, que el original omitía aunque forma parte de `HelpdeskState`.

---

### Lección 4 — Intervención humana (MEJORAS 5 y 6)

```python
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
```

- **MEJORA 5.** El original repetía este código en los dos botones, sin capturar errores. Ahora es una función.
- Comprobado ✅: «Enviar Respuesta» deja `respuesta_final` con el texto del agente y añade «Agente humano proporcionó respuesta.» al historial. «Usar RAG» aplica la respuesta del RAG.
- **MEJORA 6.** «Usar RAG» solo envía la respuesta del RAG si hubo **fuentes**. Sin fuentes, `respuesta_rag` es un aviso («No encontré información relevante…») o un error («Error interno en la búsqueda…»), y el original lo enviaba al usuario como respuesta final, marcando el ticket como resuelto por un humano. Con un texto vacío, además, el grafo no avanzaba. Comprobado ✅: en un ticket escalado sin fuentes aparece el aviso y el ticket sigue pendiente.

```python
                                # Sin fuentes, respuesta_rag es un aviso o un error, no una respuesta: no se envía al usuario.
                                if not resultado.get('fuentes') or not respuesta_rag.strip():
                                    st.warning("⚠️ No hay una respuesta RAG basada en la base de conocimiento")
                                elif continuar_ticket(ticket_data, respuesta_rag):
                                    st.success("✅ Respuesta RAG aplicada")
                                    st.rerun()
```

---

### Lección 5 — Interfaz y pequeñas correcciones (MEJORAS 7 a 11)

- **MEJORA 7.** 🔀 La lista «Flujo del Sistema» del original ponía la clasificación **antes** de la búsqueda RAG; el grafo hace lo contrario. Corregida.
- **MEJORA 8.** «Reconfigurar RAG» ahora avisa si falla.
- **MEJORA 9.** Se elimina `progress_color`, una variable que el original calculaba y nunca usaba.
- **MEJORA 10.** Los puntos suspensivos solo se añaden si la consulta se recorta:

```python
                    consulta_ticket = ticket_data['consulta']
                    resumen_consulta = consulta_ticket[:100] + ("..." if len(consulta_ticket) > 100 else "")
```

- **MEJORA 11.** Los botones no llevan f-strings sin variables.

Estadísticas del pie tras la prueba completa ✅: 5 tickets, 2 resueltos por RAG, 2 por humano y 1 pendiente (el ticket sin fuentes en el que «Usar RAG» avisó).

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo lanzo la app?

`streamlit run Tema4/helpdesk_system/1.5_app_limpio.py`. Si la barra lateral dice «RAG no configurado», pulsa «Configurar RAG» (llama a la API de embeddings).

### ¿Cómo resuelvo un ticket escalado?

En el ticket, escribe la respuesta en «✍️ Respuesta del agente» y pulsa «💾 Enviar Respuesta», o pulsa «🔄 Usar RAG» para enviar la respuesta generada por el RAG.

### ¿Cómo pruebo la app sin navegador ni API?

Con `streamlit.testing.v1.AppTest` y modelos simulados (código de prueba, no está en el archivo):

```text
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("Tema4/helpdesk_system/1.5_app_limpio.py", default_timeout=120)
at.run()
print(at.title[0].value, bool(at.exception))
```

Para no llamar a las APIs, sustituye antes `ChatDeepSeek` y `OpenAIEmbeddings` por modelos simulados, como en las pruebas de este documento.

### ¿Qué pasa si otra sesión reconfigura el RAG?

Las demás sesiones abiertas siguen funcionando: su motor RAG reabre la colección y reintenta la búsqueda (MEJORA 8 de 1.3) ✅. Todas comparten además un único checkpointer (MEJORA 11 de 1.4).

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `❌ Faltan claves en el archivo .env ...` ✅ | Falta `OPENAI_API_KEY` o `DEEPSEEK_API_KEY`. | Añádela al `.env` de la raíz. |
| `ModuleNotFoundError` en `langchain.retrievers`, `langchain.text_splitter` o `langgraph.checkpoint.sqlite` ✅ | El original usa imports de LangChain 0.x y un paquete no instalado. | Usa la versión numerada e instala `requirements.txt`. |
| «RAG no configurado» aunque existe `chroma_db` | Con el original, las rutas dependen de la carpeta actual. | Versión numerada. |
| Error al «Reconfigurar RAG» ✅ | El original borra la base abierta. | Versión numerada. |
| Un ticket que debía escalarse se responde solo ✅ | Interpretación del clasificador original. | Versión numerada (1.4, MEJORA 6). |

---

## Referencia

### Funciones

| Función | Qué hace |
|---|---|
| `verificar_rag_setup()` | `True` si existe la carpeta de `chroma_db`. |
| `configurar_rag()` | Reconstruye la base y recrea el helpdesk (MEJORA 3). |
| `crear_ticket_id()` | `"TK-"` + 6 caracteres hexadecimales en mayúsculas. |
| `procesar_consulta(consulta, ticket_id)` | Ejecuta el grafo; devuelve `(estado, historial, config)`. |
| `continuar_ticket(ticket_data, respuesta)` | `update_state` + `stream(None, ...)` (MEJORA 5). |
| `main()` | Dibuja la interfaz. |

### Datos de cada ticket (`st.session_state.tickets[id]`)

| Clave | Contenido |
|---|---|
| `usuario` | Texto del campo «Usuario» |
| `consulta` | Texto de la consulta |
| `resultado` | Estado del grafo (`get_state(config).values`) |
| `historial` | Mensajes de los nodos |
| `config` | `{"configurable": {"thread_id": id}}` |
| `timestamp` | Hora de creación (`HH:MM:SS`) |

### Variables del `.env`

| Variable | Para qué |
|---|---|
| `OPENAI_API_KEY` | Embeddings (búsqueda y reconstrucción de la base) |
| `DEEPSEEK_API_KEY` | Modelo de chat (multi-consulta, respuesta y clasificación) |

---

## Explicación

### ¿Por qué guardar el helpdesk en `st.session_state`?

Porque Streamlit vuelve a ejecutar el script en cada clic. Sin `session_state`, el grafo, la conexión a la base y los tickets se perderían en cada interacción.

### ¿Por qué usar el id del ticket como `thread_id`?

Porque así el checkpointer guarda cada ticket por separado. La app puede retomarlo después con `update_state` y `stream(None, ...)`.

### ¿Por qué recrear el helpdesk después de reconstruir la base?

Porque las instancias de Chroma abiertas antes de vaciar la colección quedan inválidas (`NotFoundError`) ✅ (1.2).

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Mostrar el progreso del grafo | `stream(..., stream_mode="updates")` |
| Conservar objetos entre clics | `st.session_state` |
| Retomar un ticket | El mismo `thread_id` + `update_state` + `stream(None, ...)` |
| Parar si falta configuración | `st.error(...)` + `st.stop()` |

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| 1 | Los numerados no se pueden importar directamente. | `import modulos_limpios`. | Lección 1 |
| 2 | Sin claves, error largo al arrancar. | Comprobación y `st.stop()` ✅. | Lección 1 |
| 3 | Reconfigurar no capturaba errores ni recreaba el helpdesk. | `try` y `crear_helpdesk()` ✅. | Lección 2 |
| 4 | Estado inicial sin `contexto_rag`. | Añadido. | Lección 3 |
| 5 | Código duplicado y sin manejo de errores al continuar. | `continuar_ticket` ✅. | Lección 4 |
| 6 | «Usar RAG» podía enviar un aviso o un error al usuario como respuesta. | Solo con fuentes; si no, aviso ✅. | Lección 4 |
| 7 | «Flujo del Sistema» en orden incorrecto. | Orden real. | Lección 5 |
| 8 | Reconfigurar no avisaba al fallar. | `st.error`. | Lección 5 |
| 9 | `progress_color` sin usar. | Eliminado. | Lección 5 |
| 10 | «...» siempre. | Solo si se recorta. | Lección 5 |
| 11 | f-strings sin variables. | Sin f. | Lección 5 |

### Lo que este documento no cubre

- La API de Streamlit en detalle: queda fuera de las fuentes permitidas (documentación de LangChain).
- El funcionamiento interno del grafo y del RAG: ver 1.3 y 1.4.

### Observaciones sobre el archivo

- **Rutas:** la app no tiene rutas propias; usa las de `config` a través de los módulos.
- **Claves:** no llama a `load_dotenv()`, porque `setup_rag` ya lo hace al importarse. La comprobación de claves va después de los imports, cuando el `.env` ya está cargado.
- El usuario (un correo) se muestra con `st.markdown`; un texto con símbolos de Markdown cambiaría el formato (sugerencia no aplicada).
- «Tickets Activos» cuenta todos los tickets, no solo los pendientes (sugerencia no aplicada).
- ⚠️ Las respuestas reales de DeepSeek no se han probado. Conviene hacer una pasada con consultas reales.

---

## Autoevaluación

1. ¿Por qué el helpdesk y los tickets se guardan en `st.session_state`?
2. ¿Qué emite `stream(..., stream_mode="updates")`?
3. ¿Qué `thread_id` usa cada ticket y para qué?
4. ¿Qué hace `continuar_ticket` paso a paso?
5. ¿Por qué la app no llama a `load_dotenv()`?
6. ¿Qué ocurre si falta `DEEPSEEK_API_KEY`?
7. ¿Por qué hay que recrear el helpdesk tras «Reconfigurar RAG»?
8. ¿Qué error tenía la lista «Flujo del Sistema» del original?
9. ¿Por qué «Usar RAG» exige que el RAG haya encontrado fuentes?

### Respuestas

1. Porque Streamlit vuelve a ejecutar el script en cada interacción; `session_state` conserva los objetos entre ejecuciones.
2. Tras cada paso, un diccionario `{nombre_del_nodo: actualización}`.
3. El id del ticket (`TK-XXXXXX`); el checkpointer guarda el estado de cada ticket por separado.
4. Guarda `respuesta_humano` con `update_state`, reanuda con `stream(None, ...)` acumulando el historial y guarda el estado final en el ticket.
5. Porque importa `setup_rag`, que ya lo llama al importarse.
6. Se muestra «Faltan claves en el archivo .env…» y `st.stop()` detiene la app.
7. Porque la instancia de Chroma del helpdesk anterior queda inválida al vaciar la colección.
8. Ponía la clasificación antes de la búsqueda RAG, al revés que el grafo.
9. Porque sin fuentes `respuesta_rag` es un aviso o un mensaje de error, que no debe llegar al usuario como respuesta; y si está vacía, el ticket ni siquiera avanzaría.

---

## Resumen

| Concepto | En una línea |
|---|---|
| App | Streamlit + grafo LangGraph con checkpointer. |
| `st.session_state` | Conserva el helpdesk y los tickets. |
| `stream_mode="updates"` | Progreso nodo a nodo para el historial. |
| `thread_id` | Un hilo por ticket. |
| `continuar_ticket` | Respuesta humana → `update_state` → `stream(None)`. |
| Claves | Se comprueban al arrancar. |

---

## Fuentes consultadas

- Streaming: https://docs.langchain.com/oss/python/langgraph/streaming
- Persistencia: https://docs.langchain.com/oss/python/langgraph/persistence
- Interrupciones: https://docs.langchain.com/oss/python/langgraph/interrupts
- Archivos de origen:
  - `Tema4/helpdesk_system/app.py` (original)
  - `Tema4/helpdesk_system/1.5_app.py` (versión comentada)
  - `Tema4/helpdesk_system/1.5_app_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
