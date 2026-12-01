# 1.1 Configuración central del helpdesk (`config.py`)

> **Cómo usar este texto.** Léelo en orden: *Antes de empezar*, *Tutorial* y, cuando lo necesites, *Guía práctica*, *Referencia* y *Explicación*. Al final hay una *Autoevaluación* con respuestas.
>
> **Procede de:** `Tema4/helpdesk_system/config.py` (original, sin numerar; orden de estudio asignado dentro del proyecto: 1.1). Versiones generadas: `Tema4/helpdesk_system/1.1_config.py` (comentada) y `Tema4/helpdesk_system/1.1_config_limpio.py` (limpia). El original no se ha modificado.
>
> **Cambios en el código.** Las rutas absolutas de Windows del original se sustituyen por rutas construidas con `RAIZ` (regla de rutas). Además, a petición del usuario, se añaden dos constantes (`MEJORA 1` y `MEJORA 2`); ver *Explicación → Cambios respecto al original*. `config.py` no usa claves, así que no lleva `load_dotenv()`.
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del archivo y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con langgraph 1.2.24, langgraph-checkpoint-sqlite 3.1.3, langchain-core 1.8.4, langchain-classic 1.1.0, langchain-chroma 1.2.0, chromadb 1.5.9, langchain-text-splitters 1.2.0, langchain-community 0.4.2, langchain-openai 1.8.5, langchain-deepseek 1.2.1, streamlit 1.67.0, python-dotenv 1.2.4 y Python 3.14.4.
>
> **Sobre las ejecuciones.** El proyecto necesita claves de API, así que no se ha ejecutado contra los modelos reales. Se ha probado con **modelos y embeddings simulados**, sobre copias de los datos en una carpeta temporal. También se ha hecho un **arranque real** de la app, sin enviar consultas: crea `ChatDeepSeek`, `OpenAIEmbeddings` y abre una copia de `chroma_db` sin llamar a ninguna API.

---

## Antes de empezar

### Qué vas a aprender

- Para qué sirve un módulo de configuración en un proyecto de varios archivos.
- Cómo calcular la raíz del curso con `RAIZ` para que las rutas funcionen desde cualquier sitio.
- Qué constantes usa el helpdesk y qué módulo usa cada una.

### Qué necesitas

- Python. Este módulo solo usa `pathlib`, de la biblioteca estándar.
- Haber visto el resto del Tema 4 ayuda a entender los módulos que lo importan (1.4 usa LangGraph).

### Mapa del tema

```text
Tema4/helpdesk_system/
├── 1.1 config            → constantes y rutas (RAIZ)                   ← ESTE DOCUMENTO
├── 1.2 setup_rag         → crea la base vectorial chroma_db a partir de docs/
├── 1.3 rag_system        → motor RAG: MultiQueryRetriever + respuesta + confianza
├── 1.4 graph             → grafo LangGraph: RAG → clasificar → respuesta o escalado humano
├── 1.5 app               → aplicación Streamlit (punto de entrada)
├── modulos_limpios.py    → hace que los archivos numerados se importen entre sí (ver 1.2)
├── docs/                 → base de conocimiento (.md)
├── chroma_db/            → base vectorial
└── helpdesk.db           → estado guardado de los tickets (SQLite)
```

### Glosario

| Término | Definición |
|---|---|
| **Constante** | Variable que no se cambia durante la ejecución. Por convenio, su nombre va en MAYÚSCULAS. |
| **Módulo de configuración** | Archivo que reúne las constantes que usan los demás módulos, para cambiarlas en un solo sitio. |
| **`pathlib`** | Módulo de la biblioteca estándar para manejar rutas como objetos (`Path`). El operador `/` une partes de una ruta. |
| **`Path(__file__)`** | Ruta del propio archivo `.py` que se está ejecutando. |
| **`.resolve()`** | Convierte una ruta en absoluta y resuelve `..` y los enlaces simbólicos. |
| **`.parent`** | La carpeta que contiene una ruta (sube un nivel). |
| **`RAIZ`** | Constante con la carpeta raíz del curso (`curso-langchain/`), calculada desde la ubicación del script. |
| **Ruta absoluta** | Ruta completa desde la raíz del disco (por ejemplo, la de Windows del original). Solo vale en el equipo donde se escribió. |
| **Embedding** | Vector de números que representa el significado de un texto. |
| **Checkpointer** | Componente de LangGraph que guarda el estado del grafo tras cada paso (ver 1.4). |

---

## Tutorial

### Preparación

Abre `Tema4/helpdesk_system/1.1_config_limpio.py`. No hace falta ejecutarlo: lo importan los demás módulos.

---

### Lección 1 — La raíz del curso (`RAIZ`)

**Objetivo:** calcular la carpeta raíz del curso a partir de la ubicación del propio archivo.

```python
from pathlib import Path

# Raíz del curso calculada desde la ubicación de este script (helpdesk_system/ -> Tema4/ -> raíz):
# funciona igual lo ejecutes desde PyCharm, la terminal o Claude Code.
RAIZ = Path(__file__).resolve().parent.parent.parent
```

| Código | Qué hace y por qué |
|---|---|
| `Path(__file__)` | Ruta de este archivo `.py`. |
| `.resolve()` | La vuelve absoluta. |
| `.parent` | Sube a `helpdesk_system/`. |
| `.parent.parent` | Sube a `Tema4/`. |
| `.parent.parent.parent` | Sube a la raíz del curso. |

```text
curso-langchain/                 ← RAIZ (.parent.parent.parent)
└── Tema4/                       ← .parent.parent
    └── helpdesk_system/         ← .parent
        └── 1.1_config_limpio.py ← Path(__file__)
```

**Puntos clave**

- `RAIZ` depende de dónde está el **archivo**, no de la carpeta desde la que lanzas el programa. Por eso las rutas funcionan desde PyCharm, la terminal o Claude Code, y en cualquier equipo.
- Comprobado ✅: al copiar el proyecto a otra carpeta y arrancar la app, la base de tickets se creó dentro de la copia y no en el repositorio.

---

### Lección 2 — Las rutas del proyecto

**Objetivo:** construir todas las rutas desde `RAIZ`.

```python
# Rutas del proyecto, construidas desde RAIZ (los demás módulos las importan de aquí).
CHROMADB_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "chroma_db")
DOCS_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "docs")
```

| Constante | Qué es | Quién la usa |
|---|---|---|
| `CHROMADB_PATH` | Carpeta de la base vectorial. | 1.2 (crearla), 1.3 y 1.4 (leerla) |
| `DOCS_PATH` | Carpeta con los `.md` de la base de conocimiento. | 1.2 |

- `str(...)` convierte el `Path` en texto, porque Chroma y `DirectoryLoader` reciben las rutas como texto.
- 🔀 El original tenía rutas absolutas de Windows de otro equipo. En este equipo apuntaban a carpetas inexistentes.

---

### Lección 3 — Modelo de embeddings

```python
# Modelo de embeddings de OpenAI (DeepSeek no ofrece embeddings): debe ser el mismo con el que se creó chroma_db.
EMBEDDINGS_MODEL = "text-embedding-3-large"
```

- Lo usan 1.2 y 1.3 para crear `OpenAIEmbeddings(model=EMBEDDINGS_MODEL)`. La documentación oficial de `OpenAIEmbeddings` usa este mismo modelo en su ejemplo.
- El proyecto usa **DeepSeek** como modelo de chat, pero el paquete `langchain-deepseek` solo ofrece `ChatDeepSeek`: no tiene embeddings ✅. Por eso los embeddings siguen siendo de OpenAI y necesitan `OPENAI_API_KEY`.
- La base `chroma_db` del repositorio tiene 7 vectores de **3072** dimensiones ✅ (comprobado en una copia). Si cambias de modelo, hay que reconstruirla.

---

### Lección 4 — Base de tickets y umbral (MEJORAS 1 y 2)

```python
# Base SQLite donde el checkpointer guarda el estado de cada ticket.
HELPDESK_DB_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "helpdesk.db")
# Confianza del RAG por encima de la cual se responde sin escalar si el modelo no decide.
UMBRAL_CONFIANZA = 0.6
```

- **MEJORA 1.** En el original, `graph.py` abría `"helpdesk.db"` con una ruta relativa, así que el archivo se creaba en la carpeta desde la que se lanzaba la app ✅. Ahora la ruta está aquí y se construye con `RAIZ`.
- **MEJORA 2.** El original escribía `0.60` a mano en `graph.py` y comparaba con `>=`, mientras su prompt decía `>0.6`. Ahora es una constante, y 1.4 compara con `>`, igual que el prompt.

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo cambio dónde se guardan los datos?

Cambia la expresión de la constante en `1.1_config_limpio.py`, siempre partiendo de `RAIZ`:

```python
CHROMADB_PATH = str(RAIZ / "Tema4" / "helpdesk_system" / "chroma_db")
```

### ¿Cómo compruebo qué rutas se están usando?

Desde un script, importa el módulo y muestra las constantes (código de prueba, no está en el archivo; lánzalo desde la raíz del curso):

```text
import sys; sys.path.insert(0, "Tema4/helpdesk_system")
import modulos_limpios, config
print(config.CHROMADB_PATH, config.HELPDESK_DB_PATH)
```

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| La app dice «RAG no configurado» aunque existe `chroma_db` | Con el original, la ruta era absoluta de otro equipo o relativa a la carpeta actual. | Usa las versiones numeradas: las rutas salen de `RAIZ`. |
| Aparece un `helpdesk.db` en otra carpeta ✅ | El original usa una ruta relativa. | Usa la versión mejorada (`HELPDESK_DB_PATH`). |
| Error de dimensiones al buscar en Chroma ⚠️ | `EMBEDDINGS_MODEL` distinto del usado al crear la base. | Reconstruye la base (1.2). |

---

## Referencia

| Constante | Valor | Usada en |
|---|---|---|
| `RAIZ` | Raíz del curso (calculada) | Solo aquí |
| `CHROMADB_PATH` | `RAIZ/Tema4/helpdesk_system/chroma_db` | 1.2, 1.3, 1.4 |
| `DOCS_PATH` | `RAIZ/Tema4/helpdesk_system/docs` | 1.2 |
| `EMBEDDINGS_MODEL` | `"text-embedding-3-large"` | 1.2, 1.3 |
| `HELPDESK_DB_PATH` | `RAIZ/Tema4/helpdesk_system/helpdesk.db` (MEJORA 1) | 1.4 |
| `UMBRAL_CONFIANZA` | `0.6` (MEJORA 2) | 1.4 |

| Número de `.parent` | Ubicación del script |
|---|---|
| 1 | `curso-langchain/archivo.py` |
| 2 | `curso-langchain/TemaN/archivo.py` |
| 3 | `curso-langchain/TemaN/Subcarpeta/archivo.py` (este caso) |

---

## Explicación

### ¿Por qué un módulo de configuración?

Porque las mismas rutas y modelos se usan en varios módulos. Si cada uno las escribiera, al cambiarlas habría que tocar varios archivos. Aquí se define todo **una vez** y los demás lo importan.

### ¿Por qué `RAIZ` y no rutas relativas?

Una ruta relativa como `"chroma_db"` se interpreta desde la carpeta desde la que **lanzas** el programa, no desde la del archivo. Con `streamlit run` desde la raíz del curso, `"chroma_db"` apuntaría a `curso-langchain/chroma_db`. `RAIZ` se calcula desde el archivo, así que no depende de eso.

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Una ruta dentro del curso | `str(RAIZ / "TemaN" / ...)` en `config.py` |
| Un valor que usan varios módulos | Una constante en `config.py` |
| Un valor que solo usa un módulo | Puede quedarse en ese módulo (por ejemplo, los modelos de chat, en 1.3 y 1.4) |

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| — | Rutas absolutas de Windows de otro equipo. | Rutas con `RAIZ` (regla de rutas). | Lecciones 1 y 2 |
| 1 | `helpdesk.db` se creaba en la carpeta actual ✅. | `HELPDESK_DB_PATH` con `RAIZ`. | Lección 4 |
| 2 | Umbral `0.60` escrito a mano y con `>=`, distinto del prompt. | `UMBRAL_CONFIANZA = 0.6`, comparado con `>`. | Lección 4 |

### Lo que este documento no cubre

- Cómo usa cada módulo estas constantes: ver 1.2 a 1.5.
- `modulos_limpios.py`: se explica en 1.2.

### Observaciones sobre el archivo

- **Rutas:** el original tenía rutas absolutas de Windows; se han sustituido por rutas con `RAIZ`.
- **Claves:** `config.py` no crea modelos; no lleva `load_dotenv()`.
- El original no termina en salto de línea: al mostrar varios archivos seguidos en la terminal, su última línea se junta con la siguiente. No afecta a Python.

---

## Autoevaluación

1. ¿Para qué sirve `config.py` en este proyecto?
2. ¿Qué hace cada parte de `Path(__file__).resolve().parent.parent.parent`?
3. ¿Por qué hacen falta tres `.parent` y no dos?
4. ¿Por qué `RAIZ` funciona igual desde cualquier carpeta?
5. ¿Por qué las rutas se envuelven en `str(...)`?
6. ¿Por qué los embeddings siguen siendo de OpenAI aunque el chat sea DeepSeek?
7. ¿Qué problema resolvía la MEJORA 1?
8. ¿Qué incoherencia corrige la MEJORA 2?

### Respuestas

1. Reúne las constantes (rutas, modelo de embeddings, base de tickets, umbral) que importan los demás módulos.
2. `Path(__file__)` es la ruta del archivo; `.resolve()` la vuelve absoluta; cada `.parent` sube un nivel: `helpdesk_system/`, `Tema4/` y la raíz.
3. Porque el archivo está dos carpetas por debajo de la raíz (`Tema4/helpdesk_system/`), y el primer `.parent` solo llega a su propia carpeta.
4. Porque se calcula desde la ubicación del archivo, no desde la carpeta desde la que se lanza el programa.
5. Porque Chroma y `DirectoryLoader` reciben las rutas como texto.
6. Porque `langchain-deepseek` solo ofrece `ChatDeepSeek`, sin embeddings, y la base existente se creó con `text-embedding-3-large`.
7. Que `helpdesk.db` se creaba en la carpeta desde la que se lanzaba la app.
8. El código comparaba con `>= 0.60` mientras el prompt decía `>0.6`; ahora hay una constante y se compara con `>`.

---

## Resumen

| Concepto | En una línea |
|---|---|
| `config.py` | Constantes compartidas por todo el proyecto. |
| `RAIZ` | Raíz del curso calculada desde el archivo; base de todas las rutas. |
| `CHROMADB_PATH` / `DOCS_PATH` | Base vectorial y documentos. |
| `EMBEDDINGS_MODEL` | `text-embedding-3-large` (OpenAI). |
| `HELPDESK_DB_PATH` | Base SQLite de los tickets. |
| `UMBRAL_CONFIANZA` | 0.6: por encima, respuesta automática si el modelo no decide. |

---

## Fuentes consultadas

- Documentación oficial de `OpenAIEmbeddings`: https://docs.langchain.com/oss/python/integrations/text_embedding/openai
- Documentación oficial de la integración con DeepSeek: https://python.langchain.com/docs/integrations/chat/deepseek, que redirige a https://docs.langchain.com/oss/python/integrations/chat/deepseek
- Archivos de origen:
  - `Tema4/helpdesk_system/config.py` (original)
  - `Tema4/helpdesk_system/1.1_config.py` (versión comentada)
  - `Tema4/helpdesk_system/1.1_config_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
