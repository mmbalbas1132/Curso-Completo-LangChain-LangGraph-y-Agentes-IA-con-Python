# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# ¿Qué es LangGraph?
#   Es una biblioteca del ecosistema LangChain para construir
#   programas como un GRAFO: un conjunto de pasos (NODOS)
#   unidos por flechas (ARISTAS) que comparten unos datos
#   comunes llamados ESTADO.
#
# `TypedDict` (de la biblioteca estándar `typing`) permite
#   declarar un diccionario indicando qué claves tiene y de
#   qué tipo es cada una. Lo usaremos para describir el estado.
#
# De `langgraph.graph` importamos:
#   - `StateGraph`: el "constructor" del grafo. Con él añades
#     nodos y aristas; todavía no se puede ejecutar.
#   - `START`: nodo virtual de ENTRADA. Una arista desde START
#     indica por qué nodo empieza el grafo.
#   - `END`: nodo virtual de SALIDA. Una arista hacia END
#     indica dónde termina un camino.
#   Ojo: START y END no son funciones tuyas; son constantes de
#   LangGraph (internamente, los textos "__start__" y "__end__").
# ============================================================
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# ============================================================
# BLOQUE 1 — ESQUEMA DEL ESTADO
# ------------------------------------------------------------
# El ESTADO es el diccionario que viaja por el grafo: cada
# nodo lo lee y devuelve los cambios que quiere hacer en él.
# El ESQUEMA declara qué claves puede tener ese diccionario:
#   - texto_original: el texto de entrada (lo das tú).
#   - texto_mayus:    lo rellenará el nodo "Mayus".
#   - longitud:       lo rellenará el nodo "Contar".
# Ojo: los tipos (str, int) documentan la intención, pero
# con TypedDict no se comprueban al ejecutar: si pasas un
# número como texto_original, el error llega después, al
# llamar a .upper() en el nodo "Mayus".
# ============================================================
# 1. Definir el esquema del estado
class State(TypedDict):
    texto_original: str
    texto_mayus: str
    longitud: int


# ============================================================
# BLOQUE 2 — CREAR EL GRAFO
# ------------------------------------------------------------
# `StateGraph(State)` crea un grafo vacío cuyo estado sigue
# el esquema `State`. Desde aquí se le añaden nodos y aristas.
# Ojo: este objeto NO tiene `invoke()`: antes hay que
# compilarlo (BLOQUE 6).
# ============================================================
# 2. Crear el grafo de estado
graph = StateGraph(State)


# ============================================================
# BLOQUE 3 — FUNCIONES DE LOS NODOS
# ------------------------------------------------------------
# Un NODO es una función normal de Python que:
#   1) recibe el estado actual (`state`, un diccionario), y
#   2) devuelve un diccionario SOLO con las claves que cambia
#      (una "actualización parcial").
# LangGraph mezcla esa actualización con el estado: como aquí
# no hay "reductores", cada clave devuelta SUSTITUYE a su
# valor anterior y las demás claves se conservan.
# ============================================================
# 3. Definir las funciones de los nodos
def poner_mayusculas(state):
    # Lee el texto de entrada y devuelve solo la clave nueva
    # "texto_mayus"; "texto_original" sigue en el estado.
    texto = state['texto_original']
    return {"texto_mayus": texto.upper()}

def contar_caracteres(state):
    # Lee "texto_mayus", que existe porque el nodo "Mayus"
    # se ejecuta antes (lo fijan las aristas del BLOQUE 5).
    # len() cuenta caracteres, incluidos los espacios.
    texto = state['texto_mayus']
    return {"longitud": len(texto)}


# ============================================================
# BLOQUE 4 — AÑADIR LOS NODOS
# ------------------------------------------------------------
# `add_node(nombre, función)` registra la función como nodo.
# El nombre ("Mayus", "Contar") es el que se usa al conectar
# aristas. Si omites el nombre, LangGraph usa el nombre de la
# función (por ejemplo, "poner_mayusculas").
# Ojo: repetir un nombre de nodo lanza un ValueError.
# ============================================================
# 4. Añadir los nodos al grafo
graph.add_node("Mayus", poner_mayusculas)
graph.add_node("Contar", contar_caracteres)


# ============================================================
# BLOQUE 5 — ARISTAS (ORDEN DE EJECUCIÓN)
# ------------------------------------------------------------
# `add_edge(origen, destino)` dice "después de origen, ejecuta
# destino", siempre (arista fija). El recorrido queda así:
#
#     START -> Mayus -> Contar -> END
#
# Ojo: sin una arista desde START, compile() falla con
# "Graph must have an entrypoint". Y una arista hacia un nodo
# que no existe también falla al compilar.
# ============================================================
# 5. Conectar los nodos en secuencia
graph.add_edge(START, "Mayus")
graph.add_edge("Mayus", "Contar")
graph.add_edge("Contar", END)


# ============================================================
# BLOQUE 6 — COMPILAR
# ------------------------------------------------------------
# `compile()` revisa la estructura del grafo y devuelve un
# grafo EJECUTABLE (clase CompiledStateGraph) con métodos
# como invoke() y stream(). Es obligatorio antes de ejecutar.
# Ojo: si añades nodos a `graph` después de compilar, el
# grafo compilado no los ve (LangGraph avisa con un warning).
# ============================================================
# 6. Compilar el grafo
compiled_graph = graph.compile()


# ============================================================
# BLOQUE 7 — INVOCAR
# ------------------------------------------------------------
# `invoke(estado_inicial)` ejecuta el grafo de principio a fin
# y devuelve el ESTADO FINAL.
# El estado inicial solo trae "texto_original"; las otras dos
# claves las añaden los nodos.
# Salida real (✅ langgraph 1.2.24, Python 3.14.4):
#   {'texto_original': 'Hola mundo', 'texto_mayus': 'HOLA MUNDO', 'longitud': 10}
# Ojo: si el estado inicial no trae "texto_original", el nodo
# "Mayus" falla con KeyError: 'texto_original'.
# ============================================================
# 7. Invocar el grafo con un estado inicial
estado_inicial = {"texto_original": "Hola mundo"}
resultado = compiled_graph.invoke(estado_inicial)
print(resultado)


# ============================================================
# 💡 SUGERENCIAS (no aplicadas — el código original se respeta)
# ============================================================
# 1) Anotar el tipo del parámetro de los nodos:
#       def poner_mayusculas(state: State) -> dict:
#    Así el editor avisa si escribes mal una clave. Es la forma
#    que usan los ejemplos oficiales. No lo aplico.
#
# 2) Envolver la parte ejecutable (BLOQUE 7) en
#       if __name__ == "__main__":
#    para poder importar el grafo desde otro archivo sin
#    ejecutarlo. No lo aplico.
#
# 3) Para ver el grafo, se puede imprimir su diagrama Mermaid:
#       print(compiled_graph.get_graph().draw_mermaid())
#    No lo aplico.
#
# 4) Ojo con las claves que devuelven los nodos: en la prueba
#    hecha con langgraph 1.2.24, una clave que no está en
#    `State` se descartó sin error. Si escribes mal el nombre
#    (p. ej. "texto_mayu"), el fallo aparece más tarde, en
#    otro nodo. Revisa los nombres. No aplico ningún cambio.
#
# Incoherencias comentarios/código: no se han detectado.
