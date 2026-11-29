# 4.1 Primer programa con LangGraph

> **Cómo usar este texto.** Léelo de arriba abajo con el script abierto al lado. El *Tutorial* recorre el código paso a paso; la *Guía práctica* y la *Referencia* sirven para consultar; la *Explicación* responde a los "¿por qué?".
>
> **Procede de:** `Tema4/primer_programa_langgraph.py` (original, sin numerar; orden de estudio asignado: 4.1). Versiones generadas: `Tema4/4.1_primer_programa_langgraph.py` (comentada) y `Tema4/4.1_primer_programa_langgraph_limpio.py` (limpia).
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del archivo y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con **langgraph 1.2.24**, langchain-core 1.8.4 y Python 3.14.4.

---

## Antes de empezar

### Qué vas a aprender

- Qué es un **grafo de estado** en LangGraph y qué papel tienen el **estado**, los **nodos** y las **aristas**.
- Cómo declarar el esquema del estado con `TypedDict`.
- Cómo escribir nodos que devuelven **actualizaciones parciales**.
- Cómo conectar nodos con `START`, `END` y `add_edge`.
- Por qué hay que **compilar** el grafo y cómo ejecutarlo con `invoke()`.

### Qué necesitas

- Python con el paquete `langgraph` instalado (`pip install langgraph`).
- **No** necesitas claves de API: el script no llama a ningún modelo de lenguaje.
- Saber qué es una función y un diccionario en Python.

### Mapa del tema

```text
Esquema (State) ──► StateGraph(State) ──► add_node ×2 ──► add_edge ×3 ──► compile() ──► invoke()
   qué datos          constructor          pasos           orden            ejecutable     resultado
```

### Glosario

| Término | Definición |
|---|---|
| **LangGraph** | Biblioteca del ecosistema LangChain para construir programas como grafos de pasos que comparten un estado. |
| **Grafo** | Conjunto de nodos unidos por aristas. Aquí describe en qué orden se ejecutan los pasos. |
| **Estado** | Diccionario compartido que recorre el grafo; cada nodo lo lee y lo actualiza. |
| **Esquema del estado** | Clase que declara qué claves tiene el estado y de qué tipo (aquí, un `TypedDict`). |
| **`TypedDict`** | Tipo de la biblioteca estándar `typing` para declarar diccionarios con claves y tipos fijos. Los tipos no se comprueban al ejecutar. |
| **Nodo** | Función de Python que recibe el estado y devuelve una actualización parcial. |
| **Actualización parcial** | Diccionario con **solo** las claves que el nodo cambia. |
| **Reductor** (*reducer*) | Función que decide cómo se combina una actualización con el valor anterior. Sin reductor, el valor nuevo **sustituye** al anterior. |
| **Arista** (*edge*) | Conexión entre dos nodos: "después de A, ejecuta B". |
| **`START` / `END`** | Nodos virtuales de entrada y de salida del grafo. |
| **Compilar** | Convertir el constructor (`StateGraph`) en un grafo ejecutable, revisando antes su estructura. |
| **`CompiledStateGraph`** | Clase del grafo compilado; tiene `invoke()`, `stream()`, etc. |

---

## Tutorial

### Preparación

Ejecuta el script desde la raíz del curso:

```bash
python Tema4/primer_programa_langgraph.py
```

Salida real ✅:

```text
{'texto_original': 'Hola mundo', 'texto_mayus': 'HOLA MUNDO', 'longitud': 10}
```

El script no lee ni escribe archivos, así que no usa rutas ni necesita `RAIZ`.

### Lección 1 — Importaciones

**Objetivo:** traer las piezas necesarias.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
```

| Código | Qué hace y por qué |
|---|---|
| `from typing import TypedDict` | Importa la herramienta para declarar el esquema del estado. |
| `StateGraph` | Constructor del grafo. La referencia oficial lo define como un grafo "cuyos nodos se comunican leyendo y escribiendo en un estado compartido". |
| `START`, `END` | Nodos virtuales de entrada y de salida. Internamente son los textos `"__start__"` y `"__end__"` ✅. |

**Puntos clave:** los ejemplos oficiales importan `TypedDict` desde `typing_extensions`; el script lo importa desde `typing`, que también funciona en las versiones actuales de Python ✅.

### Lección 2 — El esquema del estado

**Objetivo:** declarar qué datos comparten los nodos.

```python
# 1. Definir el esquema del estado
class State(TypedDict):
    texto_original: str
    texto_mayus: str
    longitud: int
```

| Código | Qué hace y por qué |
|---|---|
| `class State(TypedDict)` | Declara un diccionario con claves fijas. Es el contrato entre los nodos. |
| `texto_original: str` | Dato de entrada: lo aporta quien invoca el grafo. |
| `texto_mayus: str` | Lo rellenará el nodo `Mayus`. |
| `longitud: int` | Lo rellenará el nodo `Contar`. |

**Puntos clave:**
- La documentación oficial admite como esquema un `TypedDict`, una `dataclass` (si quieres valores por defecto) o un `BaseModel` de Pydantic (si quieres validación). Recomienda `TypedDict` o `dataclass` por rendimiento.
- Con `TypedDict` los tipos **no** se validan: si invocas con `{"texto_original": 123}`, el error aparece en el nodo (`AttributeError: 'int' object has no attribute 'upper'`) ✅.

### Lección 3 — Crear el grafo

**Objetivo:** obtener un constructor vacío ligado al esquema.

```python
# 2. Crear el grafo de estado
graph = StateGraph(State)
```

| Código | Qué hace y por qué |
|---|---|
| `StateGraph(State)` | Crea el constructor. `State` es su único argumento obligatorio (`state_schema`). |

**Puntos clave:** según la referencia oficial, `StateGraph` "es una clase constructora y no puede usarse directamente para ejecutar". De hecho, el objeto `graph` no tiene método `invoke` ✅.

### Lección 4 — Los nodos

**Objetivo:** definir los pasos del programa.

```python
# 3. Definir las funciones de los nodos
def poner_mayusculas(state):
    texto = state['texto_original']
    return {"texto_mayus": texto.upper()}

def contar_caracteres(state):
    texto = state['texto_mayus']
    return {"longitud": len(texto)}
```

| Código | Qué hace y por qué |
|---|---|
| `def poner_mayusculas(state)` | Un nodo es una función normal que recibe el estado actual. |
| `state['texto_original']` | Lee una clave del estado. |
| `return {"texto_mayus": ...}` | Devuelve **solo** la clave que cambia (actualización parcial). |
| `len(texto)` | Cuenta caracteres, espacios incluidos: `"HOLA MUNDO"` tiene 10 ✅. |

Cómo evoluciona el estado ✅:

```text
inicio        {'texto_original': 'Hola mundo'}
tras Mayus    {'texto_original': 'Hola mundo', 'texto_mayus': 'HOLA MUNDO'}
tras Contar   {'texto_original': 'Hola mundo', 'texto_mayus': 'HOLA MUNDO', 'longitud': 10}
```

**Puntos clave:**
- La documentación oficial lo explica así: "los nodos devuelven actualizaciones parciales, no el estado completo", y sin reductor "las actualizaciones sobrescriben el valor anterior".
- Un nodo debe devolver un diccionario. Si devuelve otra cosa (por ejemplo, un texto), LangGraph lanza `InvalidUpdateError: Expected dict` ✅.

### Lección 5 — Añadir los nodos

**Objetivo:** registrar las funciones en el grafo con un nombre.

```python
# 4. Añadir los nodos al grafo
graph.add_node("Mayus", poner_mayusculas)
graph.add_node("Contar", contar_caracteres)
```

| Código | Qué hace y por qué |
|---|---|
| `add_node("Mayus", poner_mayusculas)` | Registra la función con el nombre `"Mayus"`, que es el que usan las aristas. |

**Puntos clave:**
- Si omites el nombre, LangGraph usa el de la función (documentación oficial; comprobado ✅).
- Repetir un nombre lanza ``ValueError: Node `Mayus` already present.`` ✅

### Lección 6 — Las aristas

**Objetivo:** fijar el orden de ejecución.

```python
# 5. Conectar los nodos en secuencia
graph.add_edge(START, "Mayus")
graph.add_edge("Mayus", "Contar")
graph.add_edge("Contar", END)
```

```text
START ──► Mayus ──► Contar ──► END
```

| Código | Qué hace y por qué |
|---|---|
| `add_edge(START, "Mayus")` | Punto de entrada: el grafo empieza en `Mayus`. |
| `add_edge("Mayus", "Contar")` | Después de `Mayus`, siempre `Contar`. |
| `add_edge("Contar", END)` | Tras `Contar`, el grafo termina. |

**Puntos clave:** la documentación oficial indica que `add_edge` se usa cuando "siempre" quieres ir de A a B. Para elegir el camino según el estado existen las aristas condicionales (`add_conditional_edges`), que este script no usa.

### Lección 7 — Compilar

**Objetivo:** obtener un grafo ejecutable.

```python
# 6. Compilar el grafo
compiled_graph = graph.compile()
```

| Código | Qué hace y por qué |
|---|---|
| `graph.compile()` | Revisa la estructura y devuelve un `CompiledStateGraph` ✅ con `invoke()`, `stream()`, etc. |

**Puntos clave:** según la documentación oficial, hay que compilar "antes de invocar o hacer stream"; la compilación revisa la estructura del grafo y es donde se configuran opciones de ejecución como los *checkpointers* (fuera del alcance de este documento).

### Lección 8 — Invocar

**Objetivo:** ejecutar el grafo y ver el resultado.

```python
# 7. Invocar el grafo con un estado inicial
estado_inicial = {"texto_original": "Hola mundo"}
resultado = compiled_graph.invoke(estado_inicial)
print(resultado)
```

| Código | Qué hace y por qué |
|---|---|
| `estado_inicial` | Solo trae el dato de entrada; el resto lo añaden los nodos. |
| `invoke(estado_inicial)` | Ejecuta el grafo de `START` a `END` y devuelve el estado final. |
| `print(resultado)` | `{'texto_original': 'Hola mundo', 'texto_mayus': 'HOLA MUNDO', 'longitud': 10}` ✅ |

**Puntos clave:** el diccionario `estado_inicial` no se modifica: después de `invoke()` sigue teniendo solo `texto_original` ✅.

---

## Guía práctica

### ¿Cómo veo el diagrama del grafo?

La documentación oficial propone `get_graph().draw_mermaid()`, que devuelve texto Mermaid que puedes pegar en cualquier visor de Mermaid:

```python
print(compiled_graph.get_graph().draw_mermaid())
```

Para obtener una imagen PNG está `draw_mermaid_png()`. Existe también `draw_ascii()`, pero en el entorno probado pide instalar `grandalf` ✅ y no aparece en las páginas oficiales consultadas ⚠️.

### ¿Cómo veo qué devuelve cada nodo?

Usa `stream()` en lugar de `invoke()`. Con la configuración por defecto, cada iteración muestra la actualización de un nodo ✅:

```python
for paso in compiled_graph.stream({"texto_original": "Hola mundo"}):
    print(paso)
# {'Mayus': {'texto_mayus': 'HOLA MUNDO'}}
# {'Contar': {'longitud': 10}}
```

### ¿Cómo añado un tercer paso?

1. Añade la clave al esquema `State`.
2. Escribe la función del nodo y que devuelva solo esa clave.
3. Regístrala con `add_node`.
4. Cambia la arista `("Contar", END)` por `("Contar", "Nuevo")` y añade `("Nuevo", END)`.
5. Vuelve a compilar.

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `AttributeError: 'StateGraph' object has no attribute 'invoke'` | Invocas el constructor sin compilar. | Llama a `invoke()` sobre el resultado de `graph.compile()`. |
| `ValueError: Graph must have an entrypoint...` ✅ | Falta la arista desde `START`. | `graph.add_edge(START, "PrimerNodo")`. |
| `ValueError: Found edge ending at unknown node ...` ✅ | Arista hacia un nombre de nodo que no existe. | Revisa el nombre en `add_node` y en `add_edge`. |
| `ValueError: Node ... already present.` ✅ | Nombre de nodo repetido. | Usa nombres únicos. |
| `KeyError: 'texto_original'` ✅ | El estado inicial no trae la clave que lee el primer nodo. | Inclúyela en el diccionario que pasas a `invoke()`. |
| `InvalidUpdateError: Expected dict, got ...` ✅ | Un nodo no devuelve un diccionario. | Devuelve `{"clave": valor}`. |
| Una clave que debía rellenarse no aparece en el resultado ✅ | El nodo devolvió una clave mal escrita, que no está en `State`; en la prueba se descartó sin error. | Revisa que los nombres de las claves coincidan con el esquema. |
| Warning *"Adding a node to a graph that has already been compiled"* ✅ | Añades nodos después de compilar. | Añade todo antes de `compile()`, o vuelve a compilar. |

---

## Referencia

### Importaciones

| Importación | Paquete | Uso en el script |
|---|---|---|
| `TypedDict` | `typing` (estándar) | Esquema del estado |
| `StateGraph` | `langgraph.graph` | Constructor del grafo |
| `START`, `END` | `langgraph.graph` | Entrada y salida del grafo |

### Métodos y clases

| Elemento | Firma o uso | Devuelve |
|---|---|---|
| `StateGraph` | `StateGraph(state_schema, context_schema=None, *, input_schema=None, output_schema=None)` | Constructor del grafo |
| `add_node` | `add_node(nombre, función)` o `add_node(función)` | — (registra el nodo) |
| `add_edge` | `add_edge(origen, destino)` | — (registra la arista) |
| `compile` | `graph.compile()` | `CompiledStateGraph` ✅ |
| `invoke` | `compiled.invoke(estado_inicial)` | Estado final (dict) |
| `stream` | `compiled.stream(estado_inicial)` | Iterador de actualizaciones por nodo |
| `get_graph().draw_mermaid()` | `compiled.get_graph().draw_mermaid()` | Texto Mermaid |

### Claves del estado del script

| Clave | Tipo | La escribe | La lee |
|---|---|---|---|
| `texto_original` | `str` | Quien invoca | `Mayus` |
| `texto_mayus` | `str` | `Mayus` | `Contar` |
| `longitud` | `int` | `Contar` | — (resultado) |

### Tipos de esquema admitidos (documentación oficial)

| Tipo | Cuándo usarlo |
|---|---|
| `TypedDict` | Caso general; recomendado por rendimiento. |
| `dataclass` | Cuando quieres valores por defecto. |
| Pydantic `BaseModel` | Cuando necesitas validación de tipos. |

---

## Explicación

### ¿Por qué un grafo para algo que cabría en dos líneas?

Porque el objetivo del script es didáctico: muestra el esqueleto mínimo (estado, nodos, aristas, compilación, invocación) que se repite en cualquier aplicación de LangGraph. Cuando los nodos llamen a modelos o a herramientas, la estructura será la misma.

### ¿Por qué los nodos devuelven solo una parte del estado?

Porque así cada nodo solo conoce las claves de las que se ocupa. LangGraph combina la actualización con el estado; sin reductor, el valor nuevo sustituye al anterior y el resto de claves se conserva (documentación oficial; comprobado ✅).

### ¿Por qué hay que compilar?

Porque `StateGraph` es solo un constructor. La compilación revisa la estructura (por ejemplo, que haya punto de entrada y que las aristas apunten a nodos existentes ✅) y produce el objeto ejecutable.

### ¿Qué enfoque usar en cada caso?

| Necesidad | Enfoque |
|---|---|
| Pasos siempre en el mismo orden | `add_edge` (como en el script) |
| Elegir el siguiente paso según el estado | `add_conditional_edges` |
| Ver el resultado final | `invoke()` |
| Ver el resultado de cada nodo | `stream()` |
| Validar los tipos del estado | Esquema con Pydantic `BaseModel` |
| Acumular valores (por ejemplo, listas) en vez de sustituirlos | Reductor con `Annotated` |

### Lo que este documento no cubre

- Aristas condicionales, `Command` y `Send`.
- Reductores (`Annotated`, `add_messages`, `MessagesState`).
- *Checkpointers*, memoria y puntos de interrupción.
- Nodos que llaman a modelos de lenguaje.
- El documento `Tema4/Componentes_Fundamentales_De_LangGraph.md` del tema, que no se ha usado como fuente.

### Observaciones sobre el archivo

- El script no tiene rutas absolutas ni usa archivos: no ha hecho falta aplicar la corrección de rutas con `RAIZ`.
- No llama a `load_dotenv()` y no lo necesita: no usa claves de API.
- Las funciones de los nodos no anotan el tipo de `state`; los ejemplos oficiales usan `state: State`. No cambia el comportamiento.
- Importa `TypedDict` desde `typing` en lugar de `typing_extensions` (forma de los ejemplos oficiales); funciona igual en el entorno probado ✅.
- No se han detectado incoherencias entre los comentarios y el código.

---

## Autoevaluación

1. ¿Qué tres elementos forman un grafo de LangGraph?
2. ¿Para qué sirve la clase `State` del script?
3. ¿Qué devuelve un nodo: el estado completo o una parte?
4. Si un nodo devuelve una clave que ya existe y no hay reductor, ¿qué ocurre con su valor anterior?
5. ¿Qué indica la arista `add_edge(START, "Mayus")`?
6. ¿Por qué no puedes llamar a `graph.invoke(...)` directamente?
7. ¿Qué valor tiene `longitud` en la ejecución del script y por qué?
8. ¿Qué error obtienes si invocas el grafo con `{}`?
9. ¿Qué método usarías para ver la actualización de cada nodo por separado?
10. ¿Comprueba `TypedDict` los tipos al ejecutar?

### Respuestas

1. Estado, nodos y aristas.
2. Declara qué claves tiene el estado compartido y de qué tipo.
3. Una parte: solo las claves que cambia (actualización parcial).
4. Se sustituye por el nuevo.
5. Que el grafo empieza ejecutando el nodo `Mayus`.
6. Porque `StateGraph` es un constructor; hay que compilarlo antes con `compile()`.
7. `10`: `"HOLA MUNDO"` tiene 10 caracteres contando el espacio.
8. `KeyError: 'texto_original'`, porque el nodo `Mayus` lee esa clave.
9. `stream()`.
10. No; para validar tipos se usa un esquema Pydantic.

---

## Resumen

| Concepto | En una línea |
|---|---|
| Estado | Diccionario compartido que recorre el grafo. |
| `TypedDict` | Declara las claves del estado; no valida tipos al ejecutar. |
| `StateGraph(State)` | Constructor del grafo ligado al esquema. |
| Nodo | Función que recibe el estado y devuelve una actualización parcial. |
| `add_node` | Registra un nodo con un nombre. |
| `add_edge` | Fija que tras un nodo se ejecute otro. |
| `START` / `END` | Entrada y salida virtuales del grafo. |
| `compile()` | Revisa la estructura y devuelve el grafo ejecutable. |
| `invoke()` | Ejecuta el grafo y devuelve el estado final. |

---

## Fuentes consultadas

- Graph API (LangGraph): https://docs.langchain.com/oss/python/langgraph/graph-api
- Referencia de `StateGraph`: https://reference.langchain.com/python/langgraph/graph/state/StateGraph
- Visualización de grafos: https://docs.langchain.com/oss/python/langgraph/graph-api-visualize
- Archivos de origen: `Tema4/primer_programa_langgraph.py` (original), `Tema4/4.1_primer_programa_langgraph.py` (comentado) y `Tema4/4.1_primer_programa_langgraph_limpio.py` (limpio).

*Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.*
