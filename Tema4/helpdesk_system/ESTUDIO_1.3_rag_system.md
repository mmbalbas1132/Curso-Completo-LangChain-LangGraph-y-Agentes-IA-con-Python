# 1.3 Motor RAG con MultiQueryRetriever (`rag_system.py`)

> **Cómo usar este texto.** Léelo en orden: *Antes de empezar*, *Tutorial* y, cuando lo necesites, *Guía práctica*, *Referencia* y *Explicación*. Al final hay una *Autoevaluación* con respuestas.
>
> **Procede de:** `Tema4/helpdesk_system/rag_system.py` (original, sin numerar; orden de estudio asignado: 1.3). Versiones generadas: `Tema4/helpdesk_system/1.3_rag_system.py` (comentada) y `Tema4/helpdesk_system/1.3_rag_system_limpio.py` (limpia). El original no se ha modificado.
>
> **Versión mejorada.** A petición del usuario (revisión de código y uso de DeepSeek), las versiones generadas incorporan 9 mejoras (`MEJORA 1` a `MEJORA 9`). Ver *Explicación → Cambios respecto al original*. Este módulo no es ejecutable y no lleva `load_dotenv()`: el `.env` lo carga `setup_rag` (1.2) cuando la app lo importa.
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del archivo y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con las versiones indicadas en el documento 1.1 (langchain-classic 1.1.0, langchain-chroma 1.2.0, langchain-deepseek 1.2.1, Python 3.14.4, entre otras).
>
> **Sobre las ejecuciones.** No se ha llamado a DeepSeek ni a OpenAI. Las pruebas usan un **modelo de chat simulado** (responde según el prompt) y **embeddings simulados** sobre una copia de los documentos. Aquí no se describe ninguna respuesta real del modelo.

---

## Antes de empezar

### Qué vas a aprender

- Qué es un **retriever** y qué añade `MultiQueryRetriever`.
- Cómo se construye una respuesta RAG: recuperar, armar el contexto y generar.
- Cómo calcula este proyecto una **confianza** y por qué hubo que corregirla.
- Cómo se sustituye el modelo de chat por DeepSeek manteniendo los embeddings de OpenAI.

### Qué necesitas

- `langchain-classic`, `langchain-chroma`, `langchain-openai` y `langchain-deepseek` (en `requirements.txt`).
- `OPENAI_API_KEY` (embeddings) y `DEEPSEEK_API_KEY` (chat) en el `.env`.
- Los documentos 1.1 y 1.2.

### Mapa del tema

```text
Tema4/helpdesk_system/
├── 1.1 config        → constantes y rutas
├── 1.2 setup_rag     → crea chroma_db
├── 1.3 rag_system    → motor RAG                                ← ESTE DOCUMENTO
├── 1.4 graph         → grafo LangGraph (usa VectorRAGSystem)
└── 1.5 app           → aplicación Streamlit
```

### Glosario

| Término | Definición |
|---|---|
| **Retriever** | Componente que, dada una consulta, devuelve documentos relevantes (`.invoke(consulta)`). |
| **`as_retriever`** | Convierte una base vectorial en retriever. `search_kwargs={"k": 4}` pide 4 resultados. |
| **`MultiQueryRetriever`** | Retriever que usa un modelo para escribir varias versiones de la consulta, recupera documentos con cada una y devuelve la unión sin repetidos. |
| **Contexto** | Texto de los documentos recuperados que se pasa al modelo para que responda. |
| **Fuentes** | Archivos de los que salen los documentos usados. |
| **Confianza** | Puntuación de 0 a 1 que calcula este proyecto (heurística propia, no de LangChain). |
| **Heurística** | Regla aproximada que suele funcionar, sin garantía. |
| **`ChatPromptTemplate`** | Plantilla de prompt con huecos `{variable}`; `.format(...)` devuelve el texto completo. |
| **`ChatDeepSeek`** | Modelo de chat de DeepSeek en LangChain. |
| **Logger** | Objeto de `logging` que emite mensajes de un módulo; se identifica por su nombre. |

---

## Tutorial

### Preparación

Este módulo no se ejecuta solo: lo usa el grafo (1.4). Necesita que exista `chroma_db` (1.2).

---

### Lección 1 — Imports (MEJORAS 1, 2 y 3)

```python
# Chroma desde su paquete propio (langchain-chroma); la clase de langchain_community está obsoleta.
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
# En LangChain 1.x MultiQueryRetriever está en langchain_classic (langchain.retrievers ya no existe).
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from pathlib import Path
import logging
import re
import string
# from langchain_openai import ChatOpenAI
# Modelo de chat de DeepSeek en lugar de OpenAI (necesita DEEPSEEK_API_KEY en el .env).
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from typing import List, Dict, Any

# Registra config -> 1.1_config_limpio.py (ver modulos_limpios.py); se importan solo las constantes usadas.
import modulos_limpios
from config import CHROMADB_PATH, EMBEDDINGS_MODEL
```

- **MEJORA 1.** 🔀 El original importaba `from langchain.retrievers.multi_query import MultiQueryRetriever`. Con langchain 1.5.2 da `ModuleNotFoundError: No module named 'langchain.retrievers'` ✅. La guía oficial de migración a LangChain v1 dice que los retrievers como `MultiQueryRetriever` se movieron a `langchain-classic`.
- **MEJORA 2.** `ChatDeepSeek` sustituye a `ChatOpenAI`, cuyo import queda comentado.
- **MEJORA 3.** Imports explícitos de `config` en lugar de `from config import *` (ver `modulos_limpios` en 1.2).
- `re` y `string` se usan en la confianza (Lección 6), igual que la lista `PALABRAS_VACIAS` definida justo después de los imports:

```python
# Palabras frecuentes que no indican el tema de la consulta: no cuentan para la confianza.
PALABRAS_VACIAS = {
```

---

### Lección 2 — El constructor (MEJORAS 2, 3 y 4)

```python
    # Por defecto, la ruta de config (calculada desde RAIZ). Los embeddings siguen siendo de OpenAI.
    def __init__(self, chroma_path: str = CHROMADB_PATH):
        self.chroma_path = Path(chroma_path)
        self.embeddings = OpenAIEmbeddings(model=EMBEDDINGS_MODEL)
        # self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
        self.vectorstore = None
        self.retriever = None
        
        # Configurar logging para MultiQueryRetriever
        # Muestra las consultas generadas (el logger se llama como el módulo de langchain_classic).
        logging.basicConfig()
        logging.getLogger("langchain_classic.retrievers.multi_query").setLevel(logging.INFO)
```

| Código | Qué hace y por qué |
|---|---|
| `chroma_path: str = CHROMADB_PATH` | **MEJORA 3.** El original usaba `"chroma_db"`, relativo a la carpeta actual. |
| `OpenAIEmbeddings(...)` | Los mismos embeddings con que se creó la base; DeepSeek no ofrece embeddings. |
| `ChatDeepSeek(model="deepseek-chat", temperature=0)` | **MEJORA 2.** Modelo para generar las consultas y la respuesta. `temperature=0` pide respuestas lo más deterministas posible 📘. |
| `logging.getLogger("langchain_classic.retrievers.multi_query")` | **MEJORA 4.** El original activaba `"langchain.retrievers.multi_query"`, un logger que en LangChain 1.x nadie usa. El módulo instalado crea el suyo con `logging.getLogger(__name__)` ✅ (leído en el código instalado). |

---

### Lección 3 — El retriever multi-consulta (MEJORA 5)

```python
            # Crear MultiQueryRetriever
            # El modelo reescribe la consulta en varias versiones y se une lo recuperado con cada una.
            self.retriever = MultiQueryRetriever.from_llm(
                retriever=self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}  # Más documentos para mejor contexto
                ),
                llm=self.llm,
                prompt=self._get_multi_query_prompt()
            )
```

```text
consulta ──► modelo ──► versión 1 ──► retriever (k=4) ──┐
                    ├─► versión 2 ──► retriever (k=4) ──┼──► unión sin repetidos ──► documentos
                    └─► versión 3 ──► retriever (k=4) ──┘
```

- La referencia oficial describe así `MultiQueryRetriever`: *«Given a query, use an LLM to write a set of queries»* y *«Return the unique union of all retrieved docs»*. Firma de `from_llm`: `retriever`, `llm`, `prompt`, `parser_key` (obsoleto) e `include_original=False`.
- El analizador del retriever toma **cada línea** de la respuesta del modelo como una consulta y descarta las vacías ✅ (leído en `LineListOutputParser` del código instalado).
- **MEJORA 5.** El prompt original no lo decía. Si el modelo numeraba las versiones o añadía una frase de introducción, esa línea también se usaba como consulta. Ahora el prompt incluye:

```text
Escribe cada versión en una línea distinta, sin numerarlas ni añadir texto adicional.
```

- Si `chroma_db` no existe o algo falla al cargar, `retriever` queda en `None` y `buscar()` responde «Sistema RAG no disponible» ✅.

---

### Lección 4 — Buscar y responder (MEJORA 6)

`buscar(consulta)` devuelve siempre un diccionario con cuatro claves:

| Clave | Contenido |
|---|---|
| `respuesta` | Texto generado (o un mensaje si no hay resultados o hay error). |
| `confianza` | 0 a 1 (Lección 6). |
| `fuentes` | `filename` de los documentos usados, sin repetir. |
| `contexto` | **MEJORA 6.** Los fragmentos recuperados (`"Documento 1: ..."`). |

```python
            # Generar respuesta usando el contexto encontrado
            contexto = "\n\n".join(contexto_partes)
            respuesta = self._generar_respuesta(consulta, contexto)
            
            # Calcular confianza basada en la relevancia
            confianza = self._calcular_confianza(consulta, documentos)
            
            return {
                "respuesta": respuesta,
                "confianza": confianza,
                "fuentes": fuentes,
                "contexto": contexto
            }
```

**MEJORA 8. Reintento si la colección se recreó.**

```python
            try:
                documentos = self.retriever.invoke(consulta)
            except Exception:
                # La colección pudo recrearse ("Reconfigurar RAG" en otra sesión): se reabre y se reintenta una vez.
                self._load_vectorstore()
                if not self.retriever:
                    raise
                documentos = self.retriever.invoke(consulta)
```

Si «Reconfigurar RAG» (o el script 1.2) recrea la colección desde otra sesión, esta instancia apunta a una colección borrada y todas sus búsquedas fallaban. Ahora se reabre y se reintenta una vez. Comprobado ✅: después de reconstruir la base con otra instancia, la búsqueda de la instancia antigua vuelve a devolver fuentes.

- Se usan los **3 primeros** documentos recuperados para el contexto y las fuentes.
- **MEJORA 6.** El original no devolvía el contexto, y el grafo guardaba la **respuesta** en `contexto_rag`. El clasificador (1.4) evaluaba entonces la respuesta en lugar de la información encontrada.
- Si hay un error, la respuesta es un texto de error y `fuentes = []`. El grafo mejorado escala esos casos (1.4).

Salida con el modelo simulado ✅: claves `['confianza', 'contexto', 'fuentes', 'respuesta']`, fuentes `['guia_resolucion_problemas', 'manual_usuario']` y contexto que empieza por `Documento 1:`. Con embeddings simulados, los documentos recuperados no reflejan la búsqueda real.

---

### Lección 5 — Generar la respuesta (MEJORA 9)

`_generar_respuesta` rellena un `ChatPromptTemplate` con `{contexto}` y `{consulta}`. Pide responder **solo** con el contexto, decir si no basta y no inventar. Llama a `self.llm.invoke(texto)` y devuelve `response.content.strip()` 📘.

```python
        # Si el modelo falla se lanza el error: buscar() lo convierte en un resultado sin fuentes y el grafo escala.
        try:
            response = self.llm.invoke(prompt.format(consulta=consulta, contexto=contexto))
            return response.content.strip()
        except Exception as e:
            raise RuntimeError(f"Error generando respuesta: {str(e)}") from e
```

**MEJORA 9.** El original **devolvía** `"Error generando respuesta: ..."` como si fuera una respuesta, con fuentes y confianza normales. El grafo podía entregar ese texto al usuario como respuesta automática. Ahora el error se lanza (`raise ... from e` conserva el error original). `buscar()` lo captura y devuelve un resultado **sin fuentes**, y el grafo escala ✅. Con un modelo que falla, el resultado es `Error interno en la búsqueda: Error generando respuesta: ...`, con confianza 0.0, sin fuentes y con el flujo `rag → clasificar → escalado`.

---

### Lección 6 — La confianza (MEJORA 7)

**Heurística del proyecto (no es LangChain).** Mide qué parte de las palabras de la consulta aparece en los documentos recuperados y suma dos bonus.

```python
        # Palabras de la consulta sin signos (¿?¡!,.), de más de 3 letras y que no sean PALABRAS_VACIAS.
        palabras_consulta = {p.strip(string.punctuation + "¿¡") for p in consulta.lower().split()}
        palabras_consulta = {p for p in palabras_consulta if len(p) > 3 and p not in PALABRAS_VACIAS}
```

```python
            # Coincide si alguna palabra del documento empieza por la raíz (la palabra sin sus 3 últimas letras,
            # mínimo 5): cancelo ~ cancelar, pero contraseña (raíz "contras") no coincide con contrato.
            coincidencias = sum(1 for palabra in palabras_consulta
                              if any(p.startswith(palabra[:max(5, len(palabra) - 3)]) for p in palabras_doc))
```

```python
            # Media por documento evaluado: proporción de palabras de la consulta que aparecen (0 a 1).
            confianza_base = puntuacion_relevancia / (len(palabras_consulta) * len(evaluados))
```

```python
            # Los bonus se escalan con la base: sin coincidencias no suman (antes añadían unos 0.3 fijos).
            confianza_final = min(confianza_base * (1 + bonus_documentos + bonus_contenido), 1.0)
```

```text
confianza = min(base × (1 + bonus_documentos + bonus_contenido), 1.0)
  base             = media por documento (de los 3 primeros) de la proporción de palabras encontradas
  bonus_documentos = min(nº documentos / 4, 0.2)
  bonus_contenido  = min(nº palabras de los 3 documentos / 1000, 0.1)
```

**MEJORA 7.** 🔀 La fórmula original daba resultados contrarios a lo esperado ✅ (mismos documentos de prueba):

| Consulta | Documentos | Original | Mejorada |
|---|---|---|---|
| `el gato del vecino` | Sin relación («configuración del sistema…») | **0.97** | 0.0 |
| `¿Cómo cancelo mi suscripción?` | «Para cancelar la suscripción…» | **0.22** | 1.0 |
| `resetear contraseña` | Tres documentos relacionados | 1.0 | 0.81 |
| `con` | «configuración» | 1.0 | 0.3 (no queda ninguna palabra que contar) |

Causas en el original:
- Buscaba **subcadenas**: `"del"` aparece dentro de casi cualquier texto.
- **Sumaba** las coincidencias de 3 documentos y dividía solo por el número de palabras, así que la base podía pasar de 1.
- No quitaba signos: `suscripción?` no coincidía con `suscripción`.
- Sumaba unos **0.3 fijos** de bonus a cualquier resultado: `bonus_documentos` vale 0.2 en cuanto hay un documento (1/4 = 0.25 > 0.2) y `bonus_contenido` suele acercarse a 0.1.

Cambios de la versión mejorada:
- Se descartan signos, palabras de 3 letras o menos y `PALABRAS_VACIAS` (tengo, puedo, para, como…).
- Se compara por **raíz**: la palabra sin sus 3 últimas letras, con un mínimo de 5 (`cancelo` → `cance` ~ `cancelar`; `contraseña` → `contras`, que no coincide con `contrato`).
- La base es la **media** por documento.
- Los bonus **multiplican** la base: sin coincidencias, la confianza es 0.

**Ojo:** sigue siendo una aproximación por palabras ✅. «Tengo que cambiar la dirección de mi contrato», comparada con un texto sobre cambiar la contraseña, da 0.81, porque coinciden «cambiar» y la raíz «contr». La decisión principal la toma el clasificador (1.4). Una medida basada en la similitud de la propia base queda como sugerencia.

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo uso el motor desde otro módulo?

```python
from rag_system import VectorRAGSystem
```

Después: `rag = VectorRAGSystem()` y `rag.buscar("No puedo resetear mi contraseña")`, que devuelve el diccionario de la Lección 4. Antes hay que `import modulos_limpios` y tener las claves cargadas.

### ¿Cómo vuelvo a OpenAI para el chat?

Descomenta la línea de `ChatOpenAI` (import y creación) y comenta la de `ChatDeepSeek`.

### ¿Cómo veo las consultas que genera el modelo?

Ya están activadas: el logger `langchain_classic.retrievers.multi_query` con nivel `INFO` las muestra en la terminal.

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'langchain.retrievers'` ✅ | Import de LangChain 0.x en el original. | Versión numerada (MEJORA 1). |
| `Sistema RAG no disponible` ✅ | No existe `chroma_db` o falló al cargar (se imprime el error). | Crea la base (1.2). |
| `ValidationError ... DEEPSEEK_API_KEY must be set` | Falta la clave de DeepSeek. | Añádela al `.env` (la app lo comprueba al arrancar). |
| Confianza alta con documentos sin relación ✅ | Fórmula original. | Versión numerada (MEJORA 7). |
| «Collection … does not exist» tras reconstruir la base en otra sesión ✅ | La instancia apuntaba a la colección borrada. | Versión numerada (MEJORA 8). |
| El usuario recibe «Error generando respuesta: …» como respuesta | El original devolvía el error como texto. | Versión numerada (MEJORA 9). |

---

## Referencia

### Métodos de `VectorRAGSystem`

| Método | Devuelve | Qué hace |
|---|---|---|
| `__init__(chroma_path=CHROMADB_PATH)` | — | Embeddings, modelo, logger y carga de la base. |
| `_load_vectorstore()` | — | Abre Chroma y crea el `MultiQueryRetriever`. |
| `_get_multi_query_prompt()` | `ChatPromptTemplate` | Prompt de las versiones de la consulta. |
| `buscar(consulta)` | `dict` | `respuesta`, `confianza`, `fuentes`, `contexto`. |
| `_generar_respuesta(consulta, contexto)` | `str` | Respuesta del modelo basada en el contexto. |
| `_calcular_confianza(consulta, documentos)` | `float` | Heurística de 0 a 1. |

### Valores fijos de `buscar`

| Caso | `respuesta` | `confianza` | `fuentes` |
|---|---|---|---|
| Sin retriever | «Sistema RAG no disponible…» | 0.0 | `[]` |
| Sin documentos | «No encontré información relevante…» | 0.1 | `[]` |
| Documentos vacíos | «Documentos encontrados pero sin contenido útil.» | 0.2 | las encontradas |
| Error (también si falla la generación, MEJORA 9) | «Error interno en la búsqueda: …» | 0.0 | `[]` |

### Modelos

| Uso | Clase | Modelo | Clave |
|---|---|---|---|
| Chat | `ChatDeepSeek` | `deepseek-chat`, `temperature=0` | `DEEPSEEK_API_KEY` |
| Embeddings | `OpenAIEmbeddings` | `text-embedding-3-large` | `OPENAI_API_KEY` |

---

## Explicación

### ¿Por qué varias versiones de la consulta?

Porque la búsqueda por similitud depende de cómo esté escrita la consulta. Con varias formulaciones aumentan las posibilidades de dar con el fragmento correcto, por ejemplo con sinónimos o con otros términos técnicos.

### ¿Por qué devolver el contexto además de la respuesta?

Porque el clasificador (1.4) debe juzgar si **la información encontrada** responde a la consulta. Con la respuesta generada juzgaría un texto que ya ha pasado por el modelo.

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Búsqueda simple | `vectorstore.as_retriever(search_kwargs={"k": 4})` |
| Más cobertura ante distintas formulaciones | `MultiQueryRetriever.from_llm(...)` |
| Una medida de relevancia de la propia base | `similarity_search_with_score` (documentación de Chroma; no usado aquí) |

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| 1 | `langchain.retrievers` no existe en LangChain 1.x ✅; Chroma de `langchain_community`. | `langchain_classic` y `langchain_chroma`. | Lección 1 |
| 2 | Se pidió usar DeepSeek. | `ChatDeepSeek`; `ChatOpenAI` comentado. | Lecciones 1 y 2 |
| 3 | `from config import *` y ruta por defecto relativa. | Imports explícitos y `CHROMADB_PATH`. | Lecciones 1 y 2 |
| 4 | Logger con un nombre que ya no existe. | `langchain_classic.retrievers.multi_query`. | Lección 2 |
| 5 | El prompt no pedía una consulta por línea. | Instrucción añadida. | Lección 3 |
| 6 | No se devolvía el contexto. | Clave `contexto` en todas las salidas. | Lección 4 |
| 7 | Confianza inflada o desinflada ✅. | Palabras vacías, raíces, media por documento y bonus proporcionales. | Lección 6 |
| 8 | Tras recrear la colección en otra sesión, las búsquedas fallaban ✅. | Reabrir y reintentar una vez. | Lección 4 |
| 9 | Un fallo al generar se devolvía como respuesta. | Se lanza el error; resultado sin fuentes ✅. | Lección 5 |

### Lo que este documento no cubre

- Cómo usa el grafo el resultado: ver 1.4.
- `similarity_search_with_score` y otras medidas de relevancia: solo se mencionan.

### Observaciones sobre el archivo

- **Rutas y claves:** la ruta por defecto sale de `config` (`RAIZ`). No lleva `load_dotenv()`, porque no es ejecutable y el `.env` lo carga `setup_rag` al importarse desde la app.
- `logging.basicConfig()` en el constructor configura el registro de todo el programa (sugerencia no aplicada).
- ⚠️ Las respuestas reales de `deepseek-chat` no se han probado; el formato de las versiones de la consulta depende de que el modelo siga el prompt.

---

## Autoevaluación

1. ¿Qué hace `MultiQueryRetriever`?
2. ¿Cómo convierte el retriever la respuesta del modelo en consultas?
3. ¿Por qué el original no arranca con LangChain 1.x?
4. ¿Por qué los embeddings siguen siendo de OpenAI?
5. ¿Qué cuatro claves devuelve `buscar` y qué añade la MEJORA 6?
6. ¿Qué devuelve `buscar` si no existe `chroma_db`?
7. ¿Por qué el original daba 0.97 a «el gato del vecino»?
8. ¿Cómo coincide ahora una palabra de la consulta con un documento?
9. ¿Qué ocurre ahora si el modelo falla al generar la respuesta?

### Respuestas

1. Usa un modelo para escribir varias versiones de la consulta, recupera documentos con cada una y devuelve la unión sin repetidos.
2. Toma cada línea no vacía de la respuesta como una consulta.
3. Porque importa `langchain.retrievers.multi_query`, que pasó a `langchain_classic`.
4. Porque `langchain-deepseek` no ofrece embeddings y la base se creó con `text-embedding-3-large`.
5. `respuesta`, `confianza`, `fuentes` y `contexto`; la MEJORA 6 añade `contexto`, los fragmentos recuperados.
6. «Sistema RAG no disponible. Verifique la configuración.», con confianza 0.0, sin fuentes y contexto vacío.
7. Porque buscaba subcadenas (`del` está en casi cualquier texto) y sumaba las coincidencias de tres documentos.
8. Si alguna palabra del documento empieza por su raíz (la palabra sin sus 3 últimas letras, mínimo 5), tras quitar signos, palabras de 3 letras o menos y `PALABRAS_VACIAS`.
9. `_generar_respuesta` lanza el error; `buscar()` devuelve un resultado sin fuentes y el grafo escala el ticket.

---

## Resumen

| Concepto | En una línea |
|---|---|
| `MultiQueryRetriever` | Varias versiones de la consulta, unión de resultados. |
| Prompt de multi-query | Una versión por línea. |
| `buscar` | Recuperar → contexto (3 documentos) → respuesta → confianza. |
| `contexto` | Fragmentos recuperados, para el clasificador. |
| Confianza | Heurística propia de 0 a 1, corregida (bonus proporcionales). |
| Robustez | Reintento si la colección se recreó; los errores de generación no llegan al usuario. |
| DeepSeek + OpenAI | Chat con DeepSeek; embeddings con OpenAI. |

---

## Fuentes consultadas

- `MultiQueryRetriever` (referencia): https://reference.langchain.com/python/langchain-classic/retrievers/multi_query/MultiQueryRetriever y https://reference.langchain.com/python/langchain-classic/retrievers/multi_query/MultiQueryRetriever/from_llm
- Recuperación: https://docs.langchain.com/oss/python/langchain/retrieval
- Migración a LangChain v1: https://docs.langchain.com/oss/python/migrate/langchain-v1
- Chroma: https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
- `OpenAIEmbeddings`: https://docs.langchain.com/oss/python/integrations/text_embedding/openai
- DeepSeek: https://python.langchain.com/docs/integrations/chat/deepseek, que redirige a https://docs.langchain.com/oss/python/integrations/chat/deepseek
- Archivos de origen:
  - `Tema4/helpdesk_system/rag_system.py` (original)
  - `Tema4/helpdesk_system/1.3_rag_system.py` (versión comentada)
  - `Tema4/helpdesk_system/1.3_rag_system_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
