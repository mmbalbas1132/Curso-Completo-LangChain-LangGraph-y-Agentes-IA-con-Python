# 4.4 Control de flujo en LangGraph: aristas condicionales

> **Cómo usar este texto.** Léelo con el script abierto al lado. El *Tutorial* recorre el código bloque a bloque. La *Guía práctica* y la *Referencia* sirven para consultar. La *Explicación* responde a los "¿por qué?" y resume los cambios respecto al original.
>
> **Procede de:** `Tema4/control_flujo_langgraph.py` (original, sin numerar; orden de estudio asignado: 4.4). Versiones generadas: `Tema4/4.4_control_flujo_langgraph.py` (comentada) y `Tema4/4.4_control_flujo_langgraph_limpio.py` (limpia). El original no se ha modificado. La versión anterior de estas salidas se conserva como `..._v1`.
>
> **Versión mejorada.** A petición del usuario, las versiones generadas **no son idénticas al original**. Incorporan 6 mejoras (`MEJORA 1` a `MEJORA 6` en la versión comentada): `path_map`, varios ejemplos, `if __name__ == "__main__":`, validación de la entrada, anotaciones de tipos y tildes en los textos impresos. La tabla completa está en *Explicación → Cambios respecto al original*. El script no usa rutas a archivos (no necesita `RAIZ`) ni modelos con clave (no necesita `load_dotenv()`).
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
- Para qué sirve `path_map` y qué pasa sin él (comprobado ✅).
- Cómo validar la entrada para que los errores sean claros.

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
| **`isinstance(x, tipo)`** | Función de Python que dice si `x` es de ese tipo. |
| **`ValueError`** | Excepción de Python para "el valor recibido no es válido". |

---

## Tutorial

### Preparación

Lanza el script desde cualquier carpeta; no necesita `.env`:

```bash
python Tema4/4.4_control_flujo_langgraph_limpio.py
```

Salida real ✅:

```text
El número es impar
El número es par
```

---

### Lección 1 — Imports y estado

**Objetivo:** declarar qué datos recorren el grafo. Sin cambios respecto al original.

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
- `TypedDict` no comprueba que `numero` sea un entero; por eso se valida en la Lección 3.

---

### Lección 2 — Constructor y nodos

**Objetivo:** crear el grafo y sus dos ramas.

```python
# Constructor del grafo; nodos y aristas se añaden después sobre 'graph'.
graph = StateGraph(State)

# Definir los nodos del workflow
# Cada nodo devuelve solo la clave que cambia ('resultado').
def caso_par(state: State) -> dict:
    return {'resultado': 'El número es par'}

def caso_impar(state: State) -> dict:
    return {'resultado': 'El número es impar'}

graph.add_node("Par", caso_par)
graph.add_node("Impar", caso_impar)
```

| Código | Qué hace y por qué |
|---|---|
| `StateGraph(State)` | Crea el constructor del grafo con el esquema del estado. |
| `state: State` / `-> dict` | **MEJORA 5.** Anotaciones: reciben el estado y devuelven un diccionario parcial. El original no las tenía. |
| `'El número es par'` | **MEJORA 6.** Texto con tilde; el original decía `numero`. |
| `add_node("Par", caso_par)` | Registra la función con el **nombre** `"Par"`. Las aristas y la función de routing usan ese nombre, no el de la función. |

**Puntos clave**

- Los nodos no leen `state`: su texto es fijo. Lo que decide el resultado es **qué** nodo se ejecuta.

---

### Lección 3 — La función de routing (con validación)

**Objetivo:** decidir a qué nodo ir según el estado, y rechazar entradas incorrectas con un error claro.

```python
# Definir la funcion de routing para decidir la rama de ejecucion
def decidir_rama(state: State) -> str:
    # 'numero' debe existir y ser un entero (True/False no cuentan); si no, error claro.
    numero = state.get("numero")
    if not isinstance(numero, int) or isinstance(numero, bool):
        raise ValueError(f"'numero' debe ser un número entero; se recibió {numero!r}")
    # Devuelve el NOMBRE del nodo siguiente (debe coincidir con el de add_node).
    if numero % 2 == 0:
        return "Par"
    else:
        return "Impar"
```

| Código | Qué hace y por qué |
|---|---|
| `def decidir_rama(state: State) -> str` | Recibe el estado actual, igual que un nodo. La documentación oficial: *"The routing function receives the current graph state."* Devuelve un texto: el nombre del nodo. |
| `state.get("numero")` | **MEJORA 4.** Devuelve `None` si falta la clave, en lugar de `KeyError`. |
| `isinstance(numero, int)` y `isinstance(numero, bool)` | **MEJORA 4.** Solo acepta enteros. `True` y `False` cuentan como `int` en Python, por eso se excluyen aparte. |
| `raise ValueError(...)` | Error claro con el valor recibido (`!r` lo muestra con comillas si es texto). |
| `numero % 2 == 0` | El resto de dividir entre 2 es 0 si el número es par. |
| `return "Par"` / `return "Impar"` | Devuelve el **nombre** del nodo siguiente. No devuelve un diccionario: no cambia el estado. |

Comportamiento observado ✅:

| Entrada | Original | Versión mejorada |
|---|---|---|
| `{"numero": 0}`, `4`, `10` | `El numero es par` | `El número es par` |
| `{"numero": 3}`, `-7` | `El numero es impar` (`-7 % 2` vale `1`) | `El número es impar` |
| `{"numero": 2.5}` | `El numero es impar` (respuesta errónea) | `ValueError: 'numero' debe ser un número entero; se recibió 2.5` |
| `{"numero": "4"}` | `TypeError: not all arguments converted during string formatting` | `ValueError: ... se recibió '4'` |
| `{}` | `KeyError: 'numero'` | `ValueError: ... se recibió None` |
| `{"numero": True}` | `El numero es impar` (respuesta errónea) | `ValueError: ... se recibió True` |

**Puntos clave**

- Según la documentación oficial, la función de routing puede devolver un nombre de nodo, `END`, una **lista** de nombres (que se ejecutan en paralelo) u objetos `Send`. Este script solo usa el primer caso.
- 🔀 Los comentarios originales escriben "funcion" y "ejecucion" sin tilde. Se conservan tal cual, como exige la regla de preservación de comentarios; las tildes solo se han corregido en los textos que imprime el programa (MEJORA 6).

---

### Lección 4 — La arista condicional desde `START` (MEJORA 1)

**Objetivo:** conectar la entrada del grafo con las dos ramas, declarando los destinos posibles.

```python
# Añadir el edge condicional al workflow
# path_map ["Par", "Impar"]: destinos posibles (el diagrama los dibuja y un nombre erróneo da KeyError).
graph.add_conditional_edges(START, decidir_rama, ["Par", "Impar"])
```

`add_conditional_edges(origen, función, path_map)` hace que, después de `origen`, LangGraph llame a la función con el estado y vaya al nodo cuyo nombre devuelve. Como el origen es `START`, es un **punto de entrada condicional**. La documentación oficial muestra esta forma (`graph.add_conditional_edges(START, routing_function)`) y dice que se puede añadir opcionalmente el tercer argumento.

```text
                      ┌─ numero par   → "Par"   ─┐
START ─ decidir_rama ─┤                          ├─→ END
                      └─ numero impar → "Impar" ─┘
```

**MEJORA 1: `path_map`.** El original no lo tenía. Comprobado ✅:

| | Sin `path_map` (original) | Con `path_map` (mejorado) |
|---|---|---|
| Diagrama (`get_graph().draw_mermaid()`) | Solo `__start__ -.-> __end__`; no dibuja las ramas | `__start__ -.-> Par` y `__start__ -.-> Impar` |
| La función devuelve un nombre inexistente (`"Otro"`) | Aviso `wrote to unknown channel branch:to:Otro, ignoring it`; ningún nodo se ejecuta y el estado sale sin `resultado` | `KeyError: 'Otro'` |

---

### Lección 5 — Aristas finales, compilar y probar (MEJORAS 2 y 3)

**Objetivo:** cerrar el grafo y probarlo con un ejemplo de cada rama.

```python
# Conectar ambos casos al final
graph.add_edge("Par", END)
graph.add_edge("Impar", END)

compiled = graph.compile()

# Probar el grafo con ejemplos
# Solo al ejecutar el script (no al importarlo): un número impar y uno par.
if __name__ == "__main__":
    for numero in [3, 4]:
        # invoke devuelve el estado final; se imprime solo 'resultado'.
        print(compiled.invoke({"numero": numero})["resultado"])
```

| Código | Qué hace y por qué |
|---|---|
| `add_edge("Par", END)` | Arista normal: tras `"Par"`, el grafo termina. Solo se recorre si se ejecutó esa rama. |
| `compile()` | Comprueba la estructura y devuelve el grafo ejecutable. Hay que compilar antes de invocar. |
| `if __name__ == "__main__":` | **MEJORA 3.** La prueba solo se ejecuta al lanzar el script; al importarlo no imprime nada ✅. |
| `for numero in [3, 4]` | **MEJORA 2.** Un ejemplo por rama. El comentario original decía "ejemplos" y solo había uno. |
| `compiled.invoke({"numero": numero})` | Ejecuta el grafo y devuelve el estado final, por ejemplo `{'numero': 3, 'resultado': 'El número es impar'}` ✅. |

El archivo no trae ejercicios.

---

## Guía práctica

### ¿Cómo elijo el primer nodo según la entrada?

Con una arista condicional desde `START`, como en el script (Lección 4).

### ¿Cómo hago que el diagrama muestre las ramas y que un nombre erróneo dé error?

Con `path_map`, como en la versión mejorada (Lección 4). Hay otra opción comprobada ✅ que **no** está en el script: anotar los destinos en la función de routing. Funciona en la versión instalada, pero la documentación consultada solo muestra anotaciones `Literal` en nodos que devuelven `Command`, no en funciones de routing ⚠️:

```python
from typing import Literal

def decidir_rama(state) -> Literal["Par", "Impar"]:
    ...
```

`path_map` también admite un diccionario que traduce lo que devuelve la función a nombres de nodo; la documentación pone el ejemplo `{"path_a": "node_b", "path_b": "node_c"}`.

### ¿Cómo pruebo más números?

```python
for n in [0, 3, 4, -7]:
    print(n, compiled.invoke({"numero": n})["resultado"])
```

Código de prueba, no está en el script. Salida ✅: `par`, `impar`, `par`, `impar`.

### ¿Cómo veo el diagrama del grafo?

```python
print(compiled.get_graph().draw_mermaid())
```

Código de prueba, no está en el script.

### Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `ValueError: 'numero' debe ser un número entero; se recibió ...` ✅ | `numero` falta, es un texto, un decimal o `True`/`False`. | Pasa un entero: `{"numero": 4}`. |
| `KeyError` con el nombre de una rama ✅ | La función de routing devolvió un nombre que no está en `path_map`. | Corrige el nombre para que coincida con `add_node` y con `path_map`. |
| Al importar el módulo no se imprime nada ✅ | La prueba está en `if __name__ == "__main__":`. | Es lo esperado; usa `compiled.invoke(...)` desde tu código. |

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
| `"Par"` | `caso_par` | `{'resultado': 'El número es par'}` |
| `"Impar"` | `caso_impar` | `{'resultado': 'El número es impar'}` |
| — (no es nodo) | `decidir_rama` | `"Par"` o `"Impar"`; `ValueError` si `numero` no es un entero |

### `add_conditional_edges`

Firma en la versión instalada (leída con `inspect.signature`) ✅:

```text
add_conditional_edges(source, path, path_map=None)
```

| Parámetro | En el script | Qué es |
|---|---|---|
| `source` | `START` | Nodo tras el cual se decide el camino. |
| `path` | `decidir_rama` | Función de routing: recibe el estado y devuelve el destino. |
| `path_map` | `["Par", "Impar"]` (MEJORA 1) | Destinos posibles: lista de nombres o diccionario `salida → nodo`. |

### Qué puede devolver una función de routing (documentación oficial)

| Valor | Efecto | ¿En el script? |
|---|---|---|
| Nombre de un nodo | Va a ese nodo | Sí |
| `END` | Termina el grafo | No |
| Lista de nombres | Esos nodos se ejecutan en paralelo en el siguiente paso | No |
| Objetos `Send` | Map-reduce | No |

### Aristas normales y condicionales

| | `add_edge(a, b)` | `add_conditional_edges(a, f, path_map)` |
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

### ¿Por qué validar en la función de routing?

Porque es el primer código del grafo que lee `numero`. Si la entrada no es válida, el error salta allí, antes de ejecutar ningún nodo, y con un mensaje que dice qué se recibió. Sin validación, un decimal o `True` daban una respuesta errónea sin avisar ✅.

### ¿Por qué empezar desde `START`?

Porque la decisión depende solo de la entrada (`numero`) y no hace falta ningún paso previo. Si la decisión dependiera del resultado de un nodo, la arista condicional saldría de ese nodo (`add_conditional_edges("nodo", f)`).

### ¿Qué enfoque usar en cada caso?

| Necesitas… | Usa |
|---|---|
| Ir siempre de A a B | `add_edge("A", "B")` |
| Elegir el siguiente nodo según el estado | `add_conditional_edges("A", f, [destinos])` |
| Elegir el primer nodo según la entrada | `add_conditional_edges(START, f, [destinos])` |
| Ejecutar varias ramas a la vez | Que `f` devuelva una lista de nombres (documentación oficial) |

Un aviso de la documentación oficial: para cada nodo, usa aristas fijas **o** routing dinámico, no los dos, porque *"Mixing them can run both paths."* El script lo cumple: de `START` solo sale la arista condicional.

### Cambios respecto al original

| # | Problema | Cambio | Dónde |
|---|---|---|---|
| 1 | Sin `path_map`, el diagrama no mostraba las ramas y un nombre erróneo se ignoraba ✅. | `add_conditional_edges(START, decidir_rama, ["Par", "Impar"])`. | Lección 4 |
| 2 | El comentario decía "ejemplos" y solo había uno. | Bucle con un impar (`3`) y un par (`4`). | Lección 5 |
| 3 | La prueba se ejecutaba también al importar el módulo. | `if __name__ == "__main__":`. | Lección 5 |
| 4 | Sin validar `numero`: respuestas erróneas (`2.5`, `True`) o errores poco claros (`"4"`, `{}`) ✅. | `state.get` + `isinstance` + `ValueError`. | Lección 3 |
| 5 | Sin anotaciones de tipos. | `state: State`, `-> dict`, `-> str`. | Lecciones 2 y 3 |
| 6 | Textos impresos sin tilde (`numero`). | `'El número es par'` / `'El número es impar'`. Los comentarios originales se conservan sin tocar. | Lección 2 |

El AST de la versión comentada es idéntico al de la limpia ✅.

### Lo que este documento no cubre

- `Send`, `Command` y las ramas en paralelo: solo se mencionan.
- Reducers (ver el documento 4.3) y modelos de lenguaje: este script no los usa.
- Otros archivos del tema.

### Observaciones sobre el archivo

- **Rutas y claves:** no hay rutas absolutas ni modelos con clave, así que no se ha añadido `RAIZ` ni `load_dotenv()`.
- Los defectos del original (sin `path_map`, un solo ejemplo pese al comentario en plural, prueba al importar, entrada sin validar, sin anotaciones, textos sin tilde) están corregidos en las versiones generadas (tabla anterior).
- La anotación `Literal` como alternativa a `path_map` queda como sugerencia no aplicada en la versión comentada.

---

## Autoevaluación

1. ¿Qué diferencia hay entre `add_edge` y `add_conditional_edges`?
2. ¿Qué recibe y qué devuelve una función de routing?
3. ¿Por qué `decidir_rama` devuelve `"Par"` y no `"caso_par"`?
4. ¿Qué es un punto de entrada condicional y cómo se crea?
5. ¿Qué devuelve `compiled.invoke({"numero": 3})` en la versión mejorada?
6. ¿Qué ocurría en el original si la función de routing devolvía `"Otro"`? ¿Y en la versión mejorada?
7. ¿Para qué sirve `path_map`? Di dos efectos comprobados.
8. ¿Por qué se excluye `bool` aparte en la validación de `numero`?
9. ¿Qué ocurre al importar el módulo mejorado desde otro script?
10. Según la documentación, ¿qué otros valores puede devolver una función de routing además de un nombre de nodo?

### Respuestas

1. `add_edge` tiene un destino fijo; `add_conditional_edges` decide el destino al ejecutar, con una función de routing.
2. Recibe el estado actual y devuelve el nombre del nodo siguiente.
3. Porque las aristas usan el nombre registrado con `add_node` (`"Par"`), no el nombre de la función.
4. Una arista condicional que sale de `START`: `graph.add_conditional_edges(START, decidir_rama, ["Par", "Impar"])`.
5. El estado final: `{'numero': 3, 'resultado': 'El número es impar'}`.
6. En el original, LangGraph mostraba un aviso, no ejecutaba ningún nodo y el estado salía sin `resultado`. En la versión mejorada, `path_map` hace que dé `KeyError: 'Otro'`.
7. Declara los destinos posibles. Efectos: el diagrama muestra las ramas, y un nombre fuera de la lista da `KeyError`.
8. Porque en Python `True` y `False` también son `int`; sin esa exclusión, `True` se aceptaría como número.
9. Nada se imprime: la prueba está dentro de `if __name__ == "__main__":`.
10. `END`, una lista de nombres (ejecución en paralelo) u objetos `Send`.

---

## Resumen

| Concepto | En una línea |
|---|---|
| Arista normal | `add_edge(a, b)`: destino fijo. |
| Arista condicional | `add_conditional_edges(a, f, path_map)`: `f(state)` elige el destino. |
| Función de routing | Recibe el estado y devuelve un nombre de nodo; no cambia el estado. |
| Punto de entrada condicional | Arista condicional desde `START`. |
| Nombre de nodo | El de `add_node`, no el de la función. |
| `path_map` | Destinos posibles: diagrama completo y error si el nombre no existe. |
| Validación | `isinstance` + `ValueError` para rechazar entradas que no son enteros. |
| `invoke` | Devuelve el estado final completo. |

---

## Fuentes consultadas

- Documentación oficial de LangGraph (Graph API):
  - https://docs.langchain.com/oss/python/langgraph/graph-api — secciones *State*, *Default reducer*, *Nodes*, *`START` node*, *`END` node*, *Edges*, *Normal edges*, *Conditional edges*, *Conditional entry point*, *`Command`*, *Compiling your graph*.
  - https://docs.langchain.com/oss/python/langgraph/use-graph-api — *Choose control flow*.
  - https://python.langchain.com/docs/langgraph redirige a https://docs.langchain.com/oss/python/langgraph/overview (no se usó como fuente).
- Archivos de origen:
  - `Tema4/control_flujo_langgraph.py` (original)
  - `Tema4/4.4_control_flujo_langgraph.py` (versión comentada)
  - `Tema4/4.4_control_flujo_langgraph_limpio.py` (versión limpia)

Documento generado a partir de los materiales del tema y la documentación oficial de LangChain.
