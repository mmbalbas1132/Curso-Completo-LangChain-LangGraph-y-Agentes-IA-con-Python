# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Este script muestra el CONTROL DE FLUJO en LangGraph: el grafo no
# sigue siempre el mismo camino, sino que una función decide en cada
# ejecución a qué nodo ir (una ARISTA CONDICIONAL). El ejemplo es mínimo:
# según el número de entrada sea par o impar, se ejecuta un nodo u otro.
# No usa ningún modelo de lenguaje, así que no necesita claves de API.
#
# Versión MEJORADA a petición del usuario: cada cambio respecto al
# original (control_flujo_langgraph.py) va marcado con "MEJORA n" y se
# resume en las SUGERENCIAS del final. El original no se modifica.
#
# - TypedDict (typing): diccionario con claves y tipos fijos. Sirve para
#   declarar el esquema del estado. Python no comprueba esos tipos al
#   ejecutar (por eso decidir_rama valida 'numero', ver BLOQUE 4).
# - StateGraph (langgraph.graph): constructor del grafo.
# - START, END: nodos virtuales de entrada y de salida del grafo.
# ============================================================
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# ============================================================
# BLOQUE 1 — ESQUEMA DEL ESTADO
# ------------------------------------------------------------
# El ESTADO es el diccionario que recorre el grafo:
# - numero:    el número que se quiere clasificar (lo da el usuario).
# - resultado: el texto que escribe el nodo que se ejecute.
# Ninguna clave tiene reducer: cada actualización SUSTITUYE el valor.
# Ojo: 'resultado' no hace falta en la entrada; al invocar con solo
# {"numero": 3} el grafo funciona y el nodo la rellena (comprobado).
# ============================================================
# Definir el estado
class State(TypedDict):
    numero: int
    resultado: str

# ============================================================
# BLOQUE 2 — CONSTRUCTOR DEL GRAFO
# ------------------------------------------------------------
# StateGraph(State) crea el constructor del grafo con ese esquema.
# Aquí se crea al principio y los nodos y aristas se van añadiendo
# sobre la variable 'graph'.
# ============================================================
# Constructor del grafo; nodos y aristas se añaden después sobre 'graph'.
graph = StateGraph(State)

# ============================================================
# BLOQUE 3 — NODOS
# ------------------------------------------------------------
# Dos nodos, uno por rama. Cada uno recibe el estado y devuelve una
# ACTUALIZACIÓN PARCIAL: solo la clave 'resultado'.
# Ninguno usa 'state': el texto es fijo; lo que decide qué texto sale
# es QUÉ nodo se ejecuta, y eso lo decide decidir_rama (BLOQUE 4).
#
# MEJORA 5: se anotan los tipos (state: State, -> dict) para que se vea
# qué reciben y qué devuelven; el original no tenía anotaciones.
# MEJORA 6: los textos impresos llevan tilde ("número"). Los
# comentarios originales se conservan tal cual, sin tildes.
#
# add_node("Par", caso_par): registra la función con el nombre "Par".
# Ese NOMBRE (no el de la función) es el que usan las aristas y el que
# debe devolver la función de routing.
# ============================================================
# Definir los nodos del workflow
# Cada nodo devuelve solo la clave que cambia ('resultado').
def caso_par(state: State) -> dict:
    return {'resultado': 'El número es par'}

def caso_impar(state: State) -> dict:
    return {'resultado': 'El número es impar'}

graph.add_node("Par", caso_par)
graph.add_node("Impar", caso_impar)

# ============================================================
# BLOQUE 4 — FUNCIÓN DE ROUTING
# ------------------------------------------------------------
# Una FUNCIÓN DE ROUTING (de enrutamiento) recibe el estado actual y
# devuelve el nombre del nodo al que ir a continuación. No es un nodo:
# no modifica el estado, solo decide el camino.
#
# MEJORA 4: antes de decidir, comprueba que 'numero' existe y es un
# entero. En el original, sin validación (comprobado):
#   {"numero": 2.5} -> "impar" (2.5 % 2 vale 0.5, que no es 0);
#   {"numero": "4"} -> TypeError poco claro (con textos, % es el
#                     operador de formato de cadenas, no el resto);
#   {}              -> KeyError: 'numero'.
# Ahora los tres casos dan un ValueError con un mensaje claro.
# - state.get("numero") devuelve None si la clave no existe (en vez de
#   KeyError), y None no es un entero.
# - isinstance(x, int) comprueba si x es un entero. Ojo: True y False
#   también cuentan como int en Python, por eso se excluyen aparte.
#
# numero % 2 es el resto de dividir entre 2: 0 si es par, 1 si es impar.
# Con negativos también funciona: -7 % 2 vale 1 en Python (comprobado).
# ============================================================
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

# ============================================================
# BLOQUE 5 — ARISTA CONDICIONAL DESDE START
# ------------------------------------------------------------
# add_conditional_edges(origen, función_de_routing, path_map): después
# de 'origen', LangGraph llama a la función con el estado y va al nodo
# cuyo nombre devuelve. Aquí el origen es START: es un PUNTO DE ENTRADA
# CONDICIONAL (el grafo empieza en un nodo u otro según la entrada).
#
#   START --decidir_rama--> "Par"   (si numero es par)
#                        └-> "Impar" (si numero es impar)
#
# MEJORA 1: se añade el tercer parámetro, path_map, con la lista de
# destinos posibles. En el original no estaba y (comprobado):
# - el diagrama del grafo (get_graph().draw_mermaid()) no dibujaba las
#   aristas START -> Par / Impar; ahora sí;
# - un nombre de rama inexistente se ignoraba con un simple aviso y el
#   grafo terminaba sin 'resultado'; ahora da KeyError.
# ============================================================
# Añadir el edge condicional al workflow
# path_map ["Par", "Impar"]: destinos posibles (el diagrama los dibuja y un nombre erróneo da KeyError).
graph.add_conditional_edges(START, decidir_rama, ["Par", "Impar"])

# ============================================================
# BLOQUE 6 — ARISTAS HACIA EL FINAL
# ------------------------------------------------------------
# Las dos ramas terminan igual: add_edge(nodo, END) es una arista fija
# (normal) hacia el final del grafo. Solo se recorre la de la rama que
# se haya ejecutado.
# ============================================================
# Conectar ambos casos al final
graph.add_edge("Par", END)
graph.add_edge("Impar", END)

# ============================================================
# BLOQUE 7 — COMPILAR
# ------------------------------------------------------------
# compile() comprueba la estructura del grafo y devuelve el grafo
# ejecutable. Hay que compilar antes de invocar.
# ============================================================
compiled = graph.compile()

# ============================================================
# BLOQUE 8 — PRUEBA
# ------------------------------------------------------------
# MEJORA 3: la prueba va dentro de if __name__ == "__main__":, así que
# solo se ejecuta al lanzar el script, no al importarlo desde otro.
# MEJORA 2: el comentario original habla de "ejemplos" y solo había
# uno; ahora se prueban un impar (3) y un par (4), uno en cada rama.
# compiled.invoke({"numero": 3}) devuelve el estado final
# {'numero': 3, 'resultado': 'El número es impar'}; con ["resultado"]
# se imprime solo el texto. Salida real:
#   El número es impar
#   El número es par
# ============================================================
# Probar el grafo con ejemplos
# Solo al ejecutar el script (no al importarlo): un número impar y uno par.
if __name__ == "__main__":
    for numero in [3, 4]:
        # invoke devuelve el estado final; se imprime solo 'resultado'.
        print(compiled.invoke({"numero": numero})["resultado"])


# ============================================================
# 💡 SUGERENCIAS (aplicadas a petición del usuario y pendientes)
# ============================================================
# 1) Declarar los destinos de la arista condicional con path_map.
#    APLICADO (MEJORA 1).
#
# 2) Probar varios ejemplos (uno por rama). APLICADO (MEJORA 2).
#
# 3) Envolver la prueba en if __name__ == "__main__":.
#    APLICADO (MEJORA 3).
#
# 4) Comprobar que 'numero' existe y es un entero. APLICADO (MEJORA 4).
#
# 5) Anotar los tipos de nodos y función de routing.
#    APLICADO (MEJORA 5).
#
# 6) Escribir "número" con tilde en los textos impresos.
#    APLICADO (MEJORA 6) en el código. Los comentarios originales
#    ("funcion", "ejecucion") se conservan tal cual, como exige la
#    regla de preservación de comentarios.
#
# 7) Anotar decidir_rama con -> Literal["Par", "Impar"] en lugar de
#    path_map: también dibuja las ramas (comprobado), pero la
#    documentación consultada no lo muestra para funciones de routing.
#    No lo aplico (path_map ya cubre el caso).
#
# Incoherencias comentarios/código: no quedan ("ejemplos" ya es plural
# de verdad, MEJORA 2).
