# 4.4 Control de flujo en LangGraph: aristas condicionales

> **Cómo usar este texto.** Léelo con el script abierto al lado. El *Tutorial* recorre el código bloque a bloque. La *Guía práctica* y la *Referencia* sirven para consultar. La *Explicación* responde a los "¿por qué?".
>
> **Procede de:** `Tema4/control_flujo_langgraph.py` (original, sin numerar; orden de estudio asignado: 4.4). Versiones generadas: `Tema4/4.4_control_flujo_langgraph.py` (comentada) y `Tema4/4.4_control_flujo_langgraph_limpio.py` (limpia). El original no se ha modificado.
>
> **Código idéntico al original.** Las versiones generadas solo añaden comentarios: su AST es el mismo que el del original. El script no usa rutas a archivos (no necesita `RAIZ`) ni modelos con clave (no necesita `load_dotenv()`).
>
> **Marcas de procedencia:**
> - 📘 *(material del curso)*: procede solo del script y no está confirmado en la documentación oficial.
> - ⚠️ *(no contrastado)*: no se pudo confirmar en las páginas oficiales consultadas.
> - 🔀 *(discrepancia)*: la documentación oficial difiere del archivo, o el archivo se contradice a sí mismo.
> - ✅ *(ejecutado)*: comportamiento observado al ejecutar el código con langgraph 1.2.24, langchain-core 1.8.4 y Python 3.14.4.
>
> **Sobre las ejecuciones.** El script no necesita claves, así que se ha ejecutado de verdad, también desde una carpeta distinta de la suya. Los casos límite (otros números, entradas incorrectas, rama inexistente, diagrama del grafo) se han probado con pequeños scripts de prueba aparte, sin modificar los archivos del curso.

---

## Antes de empezar

### Qué vas a aprender

- Qué es una **arista condicional** y en qué se diferencia de una arista normal.
- Qué es una **función de routing** y qué debe devolver.
- Cómo hacer que el grafo **empiece** en un nodo u otro según la entrada (punto de entrada condicional).
- Qué pasa si la función de routing devuelve un nombre que no existe, y cómo evitarlo con `path_map` (comprobado ✅).

### Qué necesitas

- Python con `langgraph` instalado.
- Saber qué son el estado, los nodos y las aristas de un grafo de LangGraph. Aquí se repasan brevemente.
- No necesitas claves de API: el script no usa ningún modelo de lenguaje.

### Mapa del tema

```text
Tema4/
├── 4.1  primer_programa_langgraph        → primer grafo
├── 4.2  procesador_reuniones_langgraph   → procesador de reuniones (flujo secuencial)
├── 4.3  annotated_types_langgraph        → reducers con Annotated
└── 4.4  control_flujo_langgraph          → aristas condicionales  ← ESTE DOCUMENTO
```

### Glosario

| Término | Definición |
|---|---|
| **Estado** | Diccionario que recorre el grafo. Cada nodo lo recibe y devuelve cambios. |
| **`TypedDict`** | Clase de `typing` para declarar un diccionario con claves y tipos fijos. Python no comprueba esos tipos al ejecutar. |
| **Nodo** | Función que hace un paso del grafo. Se registra con `add_node(nombre, función)`. |
| **Actualización parcial** | Lo que devuelve un nodo: un diccionario con solo las claves que cambia. |
| **Arista normal** | Transición fija de un nodo a otro (`add_edge`). Siempre se recorre. |
| **Arista condicional** | Transición cuyo destino se decide al ejecutar, con una función de routing (`add_conditional_edges`). |
| **Función de routing** | Función que recibe el estado y devuelve el nombre del nodo siguiente. No modifica el estado. |
| **Punto de entrada condicional** | Arista condicional que sale de `START`: el grafo empieza en un nodo u otro según la entrada. |
| **`path_map`** | Tercer parámetro opcional de `add_conditional_edges`: los destinos posibles (lista o diccionario). |
| **`START` / `END`** | Nodos virtuales de entrada y salida del grafo. |
| **Operador `%`** | Resto de la división entera: `7 % 2` vale `1`, `8 % 2` vale `0`. |

---

## Tutorial

### Preparación

Lanza el script desde cualquier carpeta; no necesita `.env`:

```bash
python Tema4/4.4_control_flujo_langgraph_limpio.py
```

Salida real ✅:

```text
El numero es impar
```

---

### Lección 1 — Imports y estado

**Objetivo:** declarar qué datos recorren el grafo.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# Definir el estado
class State(TypedDict):
    numero: int
    resultado: str
```

| Código | Qué hace y por qué |
|---|---|
| `TypedDict` | Declara el esquema del estado. |
| `StateGraph, START, END` | Constructor del grafo y nodos virtuales de entrada y salida. |
| `numero: int` | El número que se clasifica; lo da quien invoca el grafo. |
| `resultado: str` | El texto que escribe el nodo que se ejecute. |

**Puntos clave**

- Ninguna clave tiene reducer: cada actualización **sustituye** el valor (reducer por defecto).
- `resultado` no hace falta en la entrada: `invoke({"numero": 3})` funciona y el nodo la rellena ✅.

---

### Lección 2 — Constructor y nodos

**Objetivo:** crear el grafo y sus dos ramas.

```python
# Constructor del grafo; nodos y aristas se añaden después sobre 'graph'.
graph = StateGraph(State)

# Definir los nodos del workflow
# Cada nodo devuelve solo la clave que cambia ('resultado').
def caso_par(state):
    return {'resultado': 'El numero es par'}

def caso_impar(state):
    return {'resultado': 'El numero es impar'}

graph.add_node("Par", caso_par)
graph.add_node("Impar", caso_impar)
```

| Código | Qué hace y por qué |
|---|---|
| `StateGraph(State)` | Crea el constructor del grafo con el esquema del estado. |
| `caso_par` / `caso_impar` | Nodos: reciben el estado y devuelven una actualización parcial con `resultado`. |
| `add_node("Par", caso_par)` | Registra la función con el **nombre** `"Par"`. Las aristas y la función de routing usan ese nombre, no el de la función. |

**Puntos clave**

- Los nodos no leen `state`: su texto es fijo. Lo que decide el resultado es **qué** nodo se ejecuta.

---

### Lección 3 — La función de routing

**Objetivo:** decidir a qué nodo ir según el estado.

```python
# Definir la funcion de routing para decidir la rama de ejecucion
def decidir_rama(state):
    # Devuelve el NOMBRE del nodo siguiente (debe coincidir con el de add_node).
    if state["numero"] % 2 == 0:
        return "Par"
    else:
        return "Impar"
```

| Código | Qué hace y por qué |
|---|---|
| `def decidir_rama(state)` | Recibe el estado actual, igual que un nodo. La documentación oficial: *"The routing function receives the current graph state."* |
| `state["numero"] % 2 == 0` | El resto de dividir entre 2 es 0 si el número es par. |
| `return "Par"` / `return "Impar"` | Devuelve el **nombre** del nodo siguiente. No devuelve un diccionario: no cambia el estado. |

Comportamiento observado ✅:

| `numero` | Rama | `resultado` |
|---|---|---|
| `0` | Par | `El numero es par` |
| `3` | Impar | `El numero es impar` |
| `4` | Par | `El numero es par` |
| `-7` | Impar | `El numero es impar` (en Python, `-7 % 2` vale `1`) |
| `10` | Par | `El numero es par` |

**Puntos clave**

- Según la documentación oficial, la función de routing puede devolver un nombre de nodo, `END`, una **lista** de nombres (que se ejecutan en paralelo) u objetos `Send`. Este script solo usa el primer caso.
- El nombre devuelto debe coincidir **exactamente** con el de `add_node` (ver Lección 4, "Ojo").

---

### Lección 4 — La arista condicional desde `START`

**Objetivo:** conectar la entrada del grafo con las dos ramas.

```python
# Añadir el edge condicional al workflow
# Arista condicional desde START: decidir_rama elige el primer nodo según el estado.
graph.add_conditional_edges(START, decidir_rama)
```

`add_conditional_edges(origen, función)` hace que, después de `origen`, LangGraph llame a la función con el estado y vaya al nodo cuyo nombre devuelve. Como el origen es `START`, es un **punto de entrada condicional**. La documentación oficial usa exactamente esta forma: `graph.add_conditional_edges(START, routing_function)`.

```text
                      ┌─ numero par   → "Par"   ─┐
START ─ decidir_rama ─┤                          ├─→ END
                      └─ numero impar → "Impar" ─┘
```

**Ojo: nombres que no existen ✅.** Si la función de routing devolviera un nombre que no está registrado (por ejemplo, `"Otro"`), LangGraph **no lanza un error**. Solo muestra un aviso (`wrote to unknown channel branch:to:Otro, ignoring it`), no ejecuta ningún nodo y el estado final sale sin `resultado`: `{'numero': 1}`. Comprobado con un grafo de prueba. Con `path_map` (Guía práctica), el mismo error da `KeyError: 'Otro'` ✅.

**Ojo: el diagrama ✅.** Sin `path_map`, el diagrama del grafo (`compiled.get_graph().draw_mermaid()`) no dibuja las aristas `START → Par` y `START → Impar`: solo muestra `__start__ -.-> __end__`. La ejecución no se ve afectada.

---

### Lección 5 — Aristas finales, compilar y probar

**Objetivo:** cerrar el grafo y ejecutarlo.

```python
# Conectar ambos casos al final
graph.add_edge("Par", END)
graph.add_edge("Impar", END)

compiled = graph.compile()

# Probar el grafo con ejemplos
# invoke devuelve el estado final; con 3 imprime 'El numero es impar'.
print(compiled.invoke({"numero": 3})["resultado"])
```

| Código | Qué hace y por qué |
|---|---|
| `add_edge("Par", END)` | Arista normal: tras `"Par"`, el grafo termina. Solo se recorre si se ejecutó esa rama. |
| `compile()` | Comprueba la estructura y devuelve el grafo ejecutable. Hay que compilar antes de invocar. |
| `compiled.invoke({"numero": 3})` | Ejecuta el grafo y devuelve el estado final: `{'numero': 3, 'resultado': 'El numero es impar'}` ✅. |
| `["resultado"]` | Toma solo el texto del estado final. |

**Puntos clave**

- 🔀 El comentario dice "Probar el grafo con **ejemplos**", pero solo hay uno.
- No hay `if __name__ == "__main__":`: la prueba se ejecuta también al importar el módulo.

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo elijo el primer nodo según la entrada?

Con una arista condicional desde `START`, como en el script (Lección 4).

### ¿Cómo hago que el diagrama muestre las ramas y que un nombre erróneo dé error?

Declara los destinos posibles. Hay dos formas, comprobadas ✅, que **no** están en el script. La opción A es la **forma oficial** (tercer argumento de `add_conditional_edges`). La opción B funciona en la versión instalada, pero la documentación consultada solo muestra anotaciones `Literal` en nodos que devuelven `Command`, no en funciones de routing ⚠️:

```python
# Opción A: path_map (tercer parámetro de add_conditional_edges)
graph.add_conditional_edges(START, decidir_rama, ["Par", "Impar"])
```

```python
# Opción B: anotar los destinos en la función de routing
from typing import Literal

def decidir_rama(state) -> Literal["Par", "Impar"]:
    ...
```

Con cualquiera de las dos, el diagrama muestra `__start__ -.-> Par` y `__start__ -.-> Impar`. Con la opción A, además, un nombre fuera de la lista da `KeyError`. `path_map` también admite un diccionario que traduce lo que devuelve la función a nombres de nodo; la documentación pone el ejemplo `{"path_a": "node_b", "path_b": "node_c"}`.

### ¿Cómo pruebo varios números?

```python
for n in [0, 3, 4, -7]:
    print(n, compiled.invoke({"numero": n})["resultado"])
```

Código de prueba, no está en el script. Salida ✅: `par`, `impar`, `par`, `impar`.

### ¿Cómo veo el diagrama del grafo?

```python
print(compiled.get_graph().draw_mermaid())
```

Código de prueba, no está en el script. Recuerda el "Ojo" de la Lección 4 sobre el diagrama sin `path_map`.

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `KeyError: 'numero'` ✅ | Se invocó sin la clave `numero` (por ejemplo, `invoke({})`). | Pasa siempre `{"numero": ...}`. |
| `TypeError: not all arguments converted during string formatting` ✅ | `numero` es un texto (`"4"`): con textos, `%` es el operador de formato, no el resto. | Pasa un entero (`4`), o convierte con `int(...)`. |
| Con `2.5` sale "impar" ✅ | `TypedDict` no valida tipos; `2.5 % 2` vale `0.5`, que no es `0`. | Pasa enteros; valida el tipo si hace falta. |
| El estado final no tiene `resultado` y aparece el aviso `unknown channel branch:to:...` ✅ | La función de routing devolvió un nombre que no existe. | Corrige el nombre; usa `path_map` para que falle con `KeyError`. |
| El diagrama no muestra las ramas ✅ | No se declararon los destinos posibles. | `path_map` o anotación `Literal` (receta anterior). |

---

## Referencia

### Importaciones

| Importación | Paquete | Uso |
|---|---|---|
| `TypedDict` | `typing` (estándar) | Esquema del estado |
| `StateGraph, START, END` | `langgraph` | Grafo y nodos virtuales |

### Claves del estado

| Clave | Tipo | Reducer | Quién la escribe |
|---|---|---|---|
| `numero` | `int` | por defecto (sustituye) | la entrada de `invoke` |
| `resultado` | `str` | por defecto | `caso_par` o `caso_impar` |

### Nodos y función de routing

| Nombre en el grafo | Función | Devuelve |
|---|---|---|
| `"Par"` | `caso_par` | `{'resultado': 'El numero es par'}` |
| `"Impar"` | `caso_impar` | `{'resultado': 'El numero es impar'}` |
| — (no es nodo) | `decidir_rama` | `"Par"` o `"Impar"` |

### `add_conditional_edges`

Firma en la versión instalada (leída con `inspect.signature`) ✅:

```text
add_conditional_edges(source, path, path_map=None)
```

| Parámetro | En el script | Qué es |
|---|---|---|
| `source` | `START` | Nodo tras el cual se decide el camino. |
| `path` | `decidir_rama` | Función de routing: recibe el estado y devuelve el destino. |
| `path_map` | no se usa | Destinos posibles: lista de nombres o diccionario `salida → nodo`. |

### Qué puede devolver una función de routing (documentación oficial)

| Valor | Efecto | ¿En el script? |
|---|---|---|
| Nombre de un nodo | Va a ese nodo | Sí |
| `END` | Termina el grafo | No |
| Lista de nombres | Esos nodos se ejecutan en paralelo en el siguiente paso | No |
| Objetos `Send` | Map-reduce | No |

### Aristas normales y condicionales

| | `add_edge(a, b)` | `add_conditional_edges(a, f)` |
|---|---|---|
| Destino | Fijo (`b`) | Lo decide `f(state)` al ejecutar |
| Se recorre | Siempre que se ejecute `a` | Solo hacia el destino elegido |
| En el script | `Par → END`, `Impar → END` | `START → Par / Impar` |

---

## Explicación

### ¿Por qué una función de routing y no un `if` dentro de un nodo?

Porque así el **camino** forma parte del grafo: LangGraph sabe qué nodo se ejecuta después y cada rama queda como un nodo separado. Un `if` dentro de un nodo haría las dos cosas en el mismo paso y el grafo no reflejaría la bifurcación. La documentación resume este patrón así: *"Conditional edges pick the next node from state."*

### ¿Por qué la función de routing no devuelve un diccionario?

Porque no actualiza el estado: solo elige el camino. Los cambios de estado los hacen los nodos (`caso_par`, `caso_impar`).

### ¿Por qué empezar desde `START`?

Porque la decisión depende solo de la entrada (`numero`) y no hace falta ningún paso previo. Si la decisión dependiera del resultado de un nodo, la arista condicional saldría de ese nodo (`add_conditional_edges("nodo", f)`).

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Ir siempre de A a B | `add_edge("A", "B")` |
| Elegir el siguiente nodo según el estado | `add_conditional_edges("A", f)` |
| Elegir el primer nodo según la entrada | `add_conditional_edges(START, f)` |
| Que el diagrama muestre las ramas y fallen los nombres erróneos | Añadir `path_map` (o anotar `Literal`) |
| Ejecutar varias ramas a la vez | Que `f` devuelva una lista de nombres (documentación oficial) |

Un aviso de la documentación oficial: para cada nodo, usa aristas fijas **o** routing dinámico, no los dos, porque *"Mixing them can run both paths."* El script lo cumple: de `START` solo sale la arista condicional.

### Lo que este documento no cubre

- `Send`, `Command` y las ramas en paralelo: solo se mencionan.
- Reducers (ver el documento 4.3) y modelos de lenguaje: este script no los usa.
- Otros archivos del tema.

### Observaciones sobre el archivo

- **Rutas y claves:** no hay rutas absolutas ni modelos con clave, así que no se ha añadido `RAIZ` ni `load_dotenv()`. El código de las versiones generadas es idéntico al original (mismo AST).
- 🔀 **Comentario en plural:** "Probar el grafo con ejemplos", pero hay un solo ejemplo.
- Sin `path_map`, un nombre de rama erróneo se ignora con un simple aviso y el diagrama no muestra las ramas ✅.
- No se valida el tipo de `numero` ✅ (2.5 → impar; `"4"` → `TypeError`).
- No hay `if __name__ == "__main__":`.
- Los textos y comentarios escriben "numero" y "funcion" sin tilde. No se cambian, porque el texto impreso forma parte del código.
- Todas estas observaciones están en las **SUGERENCIAS** de la versión comentada, sin aplicar.

---

## Autoevaluación

1. ¿Qué diferencia hay entre `add_edge` y `add_conditional_edges`?
2. ¿Qué recibe y qué devuelve una función de routing?
3. ¿Por qué `decidir_rama` devuelve `"Par"` y no `"caso_par"`?
4. ¿Qué es un punto de entrada condicional y cómo se crea?
5. ¿Qué devuelve `compiled.invoke({"numero": 3})`?
6. ¿Hace falta pasar `resultado` al invocar el grafo?
7. ¿Qué ocurre si la función de routing devuelve `"Otro"` y no hay `path_map`?
8. ¿Para qué sirve `path_map`? Di dos efectos comprobados.
9. ¿Por qué `invoke({"numero": "4"})` da `TypeError`?
10. Según la documentación, ¿qué otros valores puede devolver una función de routing además de un nombre de nodo?

### Respuestas

1. `add_edge` tiene un destino fijo; `add_conditional_edges` decide el destino al ejecutar, con una función de routing.
2. Recibe el estado actual y devuelve el nombre del nodo siguiente.
3. Porque las aristas usan el nombre registrado con `add_node` (`"Par"`), no el nombre de la función.
4. Una arista condicional que sale de `START`: `graph.add_conditional_edges(START, decidir_rama)`.
5. El estado final: `{'numero': 3, 'resultado': 'El numero es impar'}`.
6. No: el nodo la rellena ✅.
7. LangGraph muestra un aviso, no ejecuta ningún nodo y el estado final sale sin `resultado`.
8. Declara los destinos posibles. Efectos: el diagrama muestra las ramas, y un nombre fuera de la lista da `KeyError`.
9. Porque con un texto, `%` es el operador de formato de cadenas, no el resto de una división.
10. `END`, una lista de nombres (ejecución en paralelo) u objetos `Send`.

---

## Resumen

| Concepto | En una línea |
|---|---|
| Arista normal | `add_edge(a, b)`: destino fijo. |
| Arista condicional | `add_conditional_edges(a, f)`: `f(state)` elige el destino. |
| Función de routing | Recibe el estado y devuelve un nombre de nodo; no cambia el estado. |
| Punto de entrada condicional | Arista condicional desde `START`. |
| Nombre de nodo | El de `add_node`, no el de la función. |
| `path_map` | Destinos posibles: diagrama completo y error si el nombre no existe. |
| `invoke` | Devuelve el estado final completo. |

---

## Fuentes consultadas

- Documentación oficial de LangGraph (Graph API):
  - https://docs.langchain.com/oss/python/langgraph/graph-api — secciones *State*, *Default reducer*, *Nodes*, *`START` node*, *`END` node*, *Edges*, *Normal edges*, *Conditional edges*, *Conditional entry point*, *Compiling your graph*.
  - https://docs.langchain.com/oss/python/langgraph/use-graph-api — *Choose control flow*.
  - https://python.langchain.com/docs/langgraph redirige a https://docs.langchain.com/oss/python/langgraph/overview (no se usó como fuente).
- Archivos de origen:
  - `Tema4/control_flujo_langgraph.py` (original)
  - `Tema4/4.4_control_flujo_langgraph.py` (versión comentada)
  - `Tema4/4.4_control_flujo_langgraph_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
