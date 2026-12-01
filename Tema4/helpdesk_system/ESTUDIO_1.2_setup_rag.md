# 1.2 Preparación de la base de conocimiento (`setup_rag.py`)

> **Cómo usar este texto.** Léelo en orden: *Antes de empezar*, *Tutorial* y, cuando lo necesites, *Guía práctica*, *Referencia* y *Explicación*. Al final hay una *Autoevaluación* con respuestas.
>
> **Procede de:** `Tema4/helpdesk_system/setup_rag.py` (original, sin numerar; orden de estudio asignado: 1.2). Versiones generadas: `Tema4/helpdesk_system/1.2_setup_rag.py` (comentada) y `Tema4/helpdesk_system/1.2_setup_rag_limpio.py` (limpia). El original no se ha modificado.
>
> **Versión mejorada.** A petición del usuario (revisión de código), las versiones generadas incorporan 5 mejoras (`MEJORA 1` a `MEJORA 5`) y, por la regla de claves, llaman a `load_dotenv()`. Ver *Explicación → Cambios respecto al original*. El Tutorial explica el código mejorado.
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del archivo y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con las versiones indicadas en el documento 1.1 (langchain-chroma 1.2.0, chromadb 1.5.9, langchain-text-splitters 1.2.0, langchain-community 0.4.2, Python 3.14.4, entre otras).
>
> **Sobre las ejecuciones.** Crear la base llama a la API de embeddings de OpenAI y sustituye `chroma_db`. Por eso **no se ha ejecutado contra la API**: se ha ejecutado con **embeddings simulados** sobre una copia de `docs/`, en una carpeta temporal. Los conteos (3 documentos, 7 fragmentos) son reales, porque no dependen de los embeddings.

---

## Antes de empezar

### Qué vas a aprender

- Cómo se prepara una base de conocimiento para RAG: cargar, dividir, vectorizar y guardar.
- Qué hacen `DirectoryLoader`, `RecursiveCharacterTextSplitter`, `OpenAIEmbeddings` y `Chroma`.
- Cómo añadir metadatos propios a los documentos.
- Cómo reconstruir una base Chroma que ya está abierta sin que falle.
- Cómo se importan entre sí los archivos numerados (`modulos_limpios.py`).

### Qué necesitas

- `langchain-community`, `langchain-chroma`, `chromadb`, `langchain-openai`, `langchain-text-splitters` y `python-dotenv`, todos en `requirements.txt`.
- `OPENAI_API_KEY` en el `.env` de la raíz del curso (para los embeddings).
- El documento 1.1 (constantes y `RAIZ`).

### Mapa del tema

```text
Tema4/helpdesk_system/
├── 1.1 config            → constantes y rutas (RAIZ)
├── 1.2 setup_rag         → crea la base vectorial chroma_db a partir de docs/   ← ESTE DOCUMENTO
├── 1.3 rag_system        → motor RAG
├── 1.4 graph             → grafo LangGraph
├── 1.5 app               → aplicación Streamlit
└── modulos_limpios.py    → importación de los archivos numerados
```

### Glosario

| Término | Definición |
|---|---|
| **RAG** | *Retrieval-Augmented Generation*: el modelo responde apoyándose en documentos recuperados de una base de conocimiento. |
| **`Document`** | Objeto de LangChain con `page_content` (texto) y `metadata` (diccionario de datos sobre el texto). |
| **Cargador (loader)** | Clase que lee archivos y los convierte en `Document`. |
| **Chunk (fragmento)** | Trozo de un documento; se divide para que cada vector represente un texto corto. |
| **Solapamiento (overlap)** | Caracteres que se repiten entre fragmentos consecutivos para no perder contexto en los cortes. |
| **Embedding** | Vector de números que representa el significado de un texto. |
| **Base vectorial** | Base de datos que guarda vectores y busca los más parecidos a uno dado. Aquí, Chroma. |
| **Colección** | Conjunto con nombre dentro de una base Chroma (`helpdesk_knowledge`). |
| **Hash (md5)** | Resumen de longitud fija calculado a partir de un texto; el mismo texto da el mismo resumen. |
| **`load_dotenv()`** | Carga las variables del archivo `.env` como variables de entorno. |
| **`modulos_limpios`** | Módulo auxiliar del proyecto que permite importar los archivos numerados. |

---

## Tutorial

### Preparación

El script se ejecuta desde cualquier carpeta. Ojo: llama a la API de embeddings (tiene coste) y sustituye `chroma_db`.

```bash
python Tema4/helpdesk_system/1.2_setup_rag_limpio.py
```

---

### Lección 1 — Imports compatibles con LangChain 1.x (MEJORA 1)

```python
import hashlib
from typing import List
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
# Chroma desde su paquete propio (langchain-chroma); la clase de langchain_community está obsoleta.
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
# En LangChain 1.x el divisor está en langchain_text_splitters (langchain.text_splitter ya no existe).
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dotenv import load_dotenv
```

| Import | Paquete | Para qué |
|---|---|---|
| `DirectoryLoader`, `TextLoader` | `langchain-community` | Leer los `.md` de una carpeta |
| `Chroma` | `langchain-chroma` | Base vectorial (MEJORA 1) |
| `OpenAIEmbeddings` | `langchain-openai` | Calcular embeddings |
| `RecursiveCharacterTextSplitter` | `langchain-text-splitters` | Dividir en fragmentos (MEJORA 1) |
| `Document` | `langchain-core` | Tipo de los documentos |
| `load_dotenv` | `python-dotenv` | Cargar las claves |

- 🔀 El original importaba `from langchain.text_splitter import RecursiveCharacterTextSplitter`. Con langchain 1.5.2 da `ModuleNotFoundError: No module named 'langchain.text_splitter'` ✅: **el original no arranca**. La documentación oficial importa el divisor de `langchain_text_splitters`.
- La documentación oficial de Chroma importa `from langchain_chroma import Chroma`. El original usaba la clase de `langchain_community`, que funciona pero está desaconsejada.
- ⚠️ La documentación oficial indica que los cargadores de `langchain_community` *«should no longer be used»*. Se mantienen porque funcionan ✅ y la documentación consultada no muestra un sustituto directo de `DirectoryLoader`.

---

### Lección 2 — Configuración, `modulos_limpios` y claves (MEJORA 2)

```python
# Registra config -> 1.1_config_limpio.py (ver modulos_limpios.py); se importan solo las constantes usadas.
import modulos_limpios
from config import CHROMADB_PATH, DOCS_PATH, EMBEDDINGS_MODEL

# Carga las claves del .env de la raíz del curso (debe ir antes de crear modelos).
load_dotenv()
```

**`modulos_limpios.py`.** Un nombre como `1.1_config_limpio` no se puede importar con `import`, porque empieza por un número y el punto se interpreta como separador de paquetes. `modulos_limpios.py` registra un buscador de módulos que traduce los nombres del código a los archivos numerados:

```text
config      -> 1.1_config_limpio.py
setup_rag   -> 1.2_setup_rag_limpio.py
rag_system  -> 1.3_rag_system_limpio.py
graph       -> 1.4_graph_limpio.py
```

Basta con escribir `import modulos_limpios` antes de los imports del proyecto. Las versiones comentadas también importan las versiones `_limpio`, que tienen el mismo código. Los originales sin número no usan este archivo.

**MEJORA 2.** El original hacía `from config import *`. Ahora se importan solo las constantes que se usan, así se ve de dónde sale cada nombre.

**`load_dotenv()`** busca el `.env` desde la carpeta del script hacia arriba, así que encuentra el de la raíz del curso. No sobrescribe variables ya definidas. Va antes de crear `OpenAIEmbeddings`. Este script es ejecutable y crea embeddings, por eso lo lleva; la app (1.5) lo importa, y con él el `.env` queda cargado. El original no lo tenía.

---

### Lección 3 — El constructor (MEJORA 3)

```python
    # Por defecto, las rutas de config (calculadas desde RAIZ), no carpetas relativas al directorio actual.
    def __init__(self, docs_path: str = DOCS_PATH, chroma_path: str = CHROMADB_PATH):
        self.docs_path = Path(docs_path)
        self.chroma_path = Path(chroma_path)
        self.embeddings = OpenAIEmbeddings(model=EMBEDDINGS_MODEL)
        # Fragmentos de hasta 1000 caracteres con 200 de solapamiento; corta primero por párrafos.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
```

| Parámetro | Valor | Qué hace |
|---|---|---|
| `chunk_size` | `1000` | Tamaño máximo de cada fragmento, medido con `length_function`. |
| `chunk_overlap` | `200` | Solapamiento entre fragmentos consecutivos. |
| `length_function` | `len` | Mide en caracteres. |
| `separators` | párrafo, línea, `.`, `!`, `?`, `,`, espacio, `""` | Dónde intenta cortar, en orden de preferencia. El valor por defecto documentado es `["\n\n", "\n", " ", ""]`. |

**MEJORA 3.** El original usaba por defecto `"docs"` y `"./chroma_db"`, que son relativas a la carpeta desde la que se lanza el programa. La app crea `DocumentProcessor()` **sin argumentos**: lanzada desde otra carpeta, buscaba la base en el sitio equivocado. Ahora los valores por defecto son las rutas de `config`.

---

### Lección 4 — Cargar y etiquetar los documentos (MEJORA 4)

`load_documents` usa `DirectoryLoader(str(self.docs_path), glob="*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})` y añade metadatos a cada documento (ver el archivo completo):

| Metadato | Origen |
|---|---|
| `source` | Lo pone el cargador: ruta del archivo ✅ |
| `filename` | Nombre sin extensión (`Path(...).stem`) |
| `doc_type` | `_get_doc_type(filename)` |
| `doc_id` | Primeros 8 caracteres del md5 del contenido |

```python
        # También reconoce el nombre en español (guia_resolucion_problemas.md).
        elif "troubleshooting" in filename.lower() or "resolucion" in filename.lower():
            return "troubleshooting"
```

**MEJORA 4.** 🔀 El original solo buscaba `"troubleshooting"`, pero el archivo se llama `guia_resolucion_problemas.md`: quedaba como `"general"`. En una copia de la base del repositorio, sus 3 fragmentos tienen `doc_type = general` ✅. Con la mejora salen los tipos `faq`, `manual` y `troubleshooting` ✅. **Ojo:** la base `chroma_db` actual se creó con el original; el tipo correcto aparece al reconstruirla.

---

### Lección 5 — Dividir en fragmentos

`split_documents` divide los documentos y añade `chunk_id` (posición) y `chunk_size` (caracteres). Con los tres `.md` actuales salen **7 fragmentos** ✅, los mismos que tiene la base del repositorio.

---

### Lección 6 — Crear la base vectorial (MEJORA 5)

```python
        # Limpiar directorio anterior si existe
        # Se vacía la colección en vez de borrar la carpeta: con la base abierta, borrarla hace fallar a Chroma.
        if self.chroma_path.exists():
            Chroma(
                persist_directory=str(self.chroma_path),
                embedding_function=self.embeddings,
                collection_name="helpdesk_knowledge"
            ).delete_collection()
        
        # Crear vectorstore
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.chroma_path),
            collection_name="helpdesk_knowledge"
        )
```

- `Chroma.from_documents(...)` calcula el embedding de cada fragmento y lo guarda en `persist_directory`, en la colección `helpdesk_knowledge`.
- **MEJORA 5.** El original borraba la carpeta con `shutil.rmtree`. Si la base ya estaba abierta en el mismo proceso (en la app, el helpdesk la abre al arrancar), la reconstrucción fallaba ✅:

```text
chromadb.errors.InternalError: ... attempt to write a readonly database
```

  Con `delete_collection()` seguido de `from_documents` se reconstruye sin error ✅ (7 vectores). Las instancias abiertas antes quedan inválidas (`NotFoundError`) ✅; por eso la app recrea el helpdesk después (1.5).
- ⚠️ `from_documents` y `delete_collection` no aparecen en la página de Chroma consultada; su comportamiento se ha comprobado al ejecutar.

---

### Lección 7 — Cargar, preparar y probar

- `load_existing_vectorstore()` abre la colección sin recalcular embeddings; si la carpeta no existe, lanza `FileNotFoundError`.
- `setup_rag_system(force_rebuild)`: si la base existe y no se fuerza, la carga. Si no, encadena cargar → dividir → crear. Devuelve `None` si no hay documentos.
- `test_search(vectorstore, query)` usa `similarity_search(query, k=3)` y muestra tipo, archivo y 200 caracteres.
- `main()` reconstruye siempre la base y prueba cuatro búsquedas. Salida con embeddings simulados ✅:

```text
✅ Cargados 3 documentos
✅ Creados 7 chunks
📊 Total de vectores: 7
✅ Sistema RAG configurado exitosamente
```

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo reconstruyo la base?

Ejecuta el script (Preparación), o usa «Reconfigurar RAG» en la app. Las dos opciones llaman a la API de embeddings.

### ¿Cómo pruebo sin gastar llamadas?

Sustituye los embeddings por `DeterministicFakeEmbedding` de `langchain_core.embeddings` y usa otra carpeta. Código de prueba, no está en el archivo:

```text
from langchain_core.embeddings import DeterministicFakeEmbedding
p = DocumentProcessor(chroma_path="/tmp/prueba_chroma")
p.embeddings = DeterministicFakeEmbedding(size=64)
vs = p.setup_rag_system(force_rebuild=True)
```

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'langchain.text_splitter'` ✅ | El original usa un import de LangChain 0.x. | Usa la versión numerada (MEJORA 1). |
| `attempt to write a readonly database` al reconstruir ✅ | El original borra la carpeta con la base abierta. | Usa la versión numerada (MEJORA 5). |
| `⚠️ No se encontraron documentos para procesar` | `DOCS_PATH` vacío o incorrecto. | Revisa `docs/` y `config`. |
| La guía aparece como `general` ✅ | Base creada con el original. | Reconstruye la base. |
| Error de autenticación de OpenAI ⚠️ | Falta `OPENAI_API_KEY`. | Añádela al `.env`. |

---

## Referencia

### Métodos de `DocumentProcessor`

| Método | Devuelve | Qué hace |
|---|---|---|
| `__init__(docs_path, chroma_path)` | — | Rutas (por defecto, de `config`), embeddings y divisor. |
| `load_documents()` | `List[Document]` | Carga los `.md` y añade metadatos. |
| `_get_doc_type(filename)` | `str` | `faq`, `manual`, `troubleshooting` o `general`. |
| `_generate_doc_id(content)` | `str` | 8 caracteres del md5. |
| `split_documents(documents)` | `List[Document]` | Fragmentos con `chunk_id` y `chunk_size`. |
| `create_vectorstore(documents)` | `Chroma` | Vacía la colección si existe y la crea. |
| `load_existing_vectorstore()` | `Chroma` | Abre la base existente. |
| `setup_rag_system(force_rebuild)` | `Chroma` o `None` | Proceso completo. |
| `test_search(vectorstore, query)` | `List[Document]` | Búsqueda de prueba (k=3). |

### Metadatos de cada fragmento

`source`, `filename`, `doc_type`, `doc_id`, `chunk_id` y `chunk_size` (claves comprobadas en una copia de la base ✅).

---

## Explicación

### ¿Por qué dividir en fragmentos?

Para que cada vector represente un texto corto y concreto. Así la búsqueda devuelve el trozo relevante y no un documento entero. El solapamiento evita perder el contexto en los cortes.

### ¿Por qué vaciar la colección en vez de borrar la carpeta?

Porque Chroma mantiene abierta la base del proceso. Si borras sus archivos por debajo, la siguiente escritura falla ✅. Vaciar la colección se hace a través de Chroma y deja la base coherente.

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Crear la base desde cero | `setup_rag_system(force_rebuild=True)` |
| Usar la base existente | `load_existing_vectorstore()` |
| Probar sin coste | Embeddings simulados y otra carpeta |

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| — | No cargaba el `.env`. | `load_dotenv()` (regla de claves). | Lección 2 |
| 1 | `langchain.text_splitter` no existe en LangChain 1.x ✅; Chroma desde `langchain_community`. | `langchain_text_splitters` y `langchain_chroma`. | Lección 1 |
| 2 | `from config import *`. | Imports explícitos y `modulos_limpios`. | Lección 2 |
| 3 | Rutas por defecto relativas a la carpeta actual. | Rutas de `config`. | Lección 3 |
| 4 | La guía de resolución quedaba como `general` ✅. | Reconoce `resolucion`. | Lección 4 |
| 5 | Reconstruir con la base abierta fallaba ✅. | `delete_collection()` en vez de `rmtree`. | Lección 6 |

### Lo que este documento no cubre

- Cómo se busca en la base y se genera la respuesta: ver 1.3.
- El contenido de `docs/`: es material de datos, no código del curso.

### Observaciones sobre el archivo

- **Rutas:** el original las tomaba de `config.py`, que tenía rutas absolutas de Windows; ahora salen de `RAIZ` (1.1).
- **Claves:** se ha añadido `load_dotenv()`.
- `print(f"📊 Total de vectores: {len(documents)}")` cuenta los fragmentos recibidos, que es el número de vectores creados.
- La base `chroma_db` del repositorio no se ha reconstruido: hacerlo tiene coste y modifica datos versionados.

---

## Autoevaluación

1. ¿Qué cuatro pasos sigue el script para preparar la base?
2. ¿Por qué no arranca el original con las versiones instaladas?
3. ¿Para qué sirve `modulos_limpios.py`?
4. ¿Qué problema tenían los valores por defecto `"docs"` y `"./chroma_db"`?
5. ¿Qué hacen `chunk_size` y `chunk_overlap`?
6. ¿Qué metadatos añade `load_documents` y cuál pone el cargador?
7. ¿Por qué la guía de resolución quedaba como `general`?
8. ¿Qué error daba reconstruir la base con ella abierta, y cómo se evita?
9. ¿Por qué este script sí llama a `load_dotenv()`?

### Respuestas

1. Cargar los `.md`, dividirlos en fragmentos, calcular sus embeddings y guardarlos en Chroma.
2. Porque importa `langchain.text_splitter`, que no existe en LangChain 1.x (`ModuleNotFoundError`).
3. Para que los nombres `config`, `setup_rag`, `rag_system` y `graph` carguen los archivos numerados `_limpio`, que no se pueden importar directamente.
4. Que eran relativos a la carpeta desde la que se lanza el programa, y la app usa esos valores.
5. El tamaño máximo de cada fragmento (en caracteres) y los caracteres que se repiten entre fragmentos consecutivos.
6. `filename`, `doc_type` y `doc_id`; `source` lo pone el cargador.
7. Porque se buscaba `troubleshooting` en el nombre y el archivo se llama `guia_resolucion_problemas`.
8. `attempt to write a readonly database`; se evita vaciando la colección con `delete_collection()` en lugar de borrar la carpeta.
9. Porque es ejecutable y crea `OpenAIEmbeddings`, que necesita `OPENAI_API_KEY`.

---

## Resumen

| Concepto | En una línea |
|---|---|
| `DirectoryLoader` + `TextLoader` | Cargan los `.md` de una carpeta como `Document`. |
| `RecursiveCharacterTextSplitter` | Divide en fragmentos de 1000 caracteres con 200 de solapamiento. |
| Metadatos propios | `filename`, `doc_type`, `doc_id`, `chunk_id`, `chunk_size`. |
| `Chroma.from_documents` | Calcula embeddings y guarda la base. |
| `delete_collection()` | Vacía la colección para reconstruirla sin errores. |
| `modulos_limpios` | Permite importar los archivos numerados. |

---

## Fuentes consultadas

- Chroma: https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
- `RecursiveCharacterTextSplitter`: https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter
- Cargadores de documentos: https://docs.langchain.com/oss/python/integrations/document_loaders
- `OpenAIEmbeddings`: https://docs.langchain.com/oss/python/integrations/text_embedding/openai
- Migración a LangChain v1: https://docs.langchain.com/oss/python/migrate/langchain-v1
- Archivos de origen:
  - `Tema4/helpdesk_system/setup_rag.py` (original)
  - `Tema4/helpdesk_system/1.2_setup_rag.py` (versión comentada)
  - `Tema4/helpdesk_system/1.2_setup_rag_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
