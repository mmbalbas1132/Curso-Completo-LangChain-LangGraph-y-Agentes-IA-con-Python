# ============================================================
# BLOQUE 0 — IMPORTS
# ------------------------------------------------------------
# Este script muestra el CONTROL DE FLUJO en LangGraph: el grafo no
# sigue siempre el mismo camino, sino que una función decide en cada
# ejecución a qué nodo ir (una ARISTA CONDICIONAL). El ejemplo es mínimo:
# según el número de entrada sea par o impar, se ejecuta un nodo u otro.
# No usa ningún modelo de lenguaje, así que no necesita claves de API.
#
# - TypedDict (typing): diccionario con claves y tipos fijos. Sirve para
#   declarar el esquema del estado. Python no comprueba esos tipos al
#   ejecutar.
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
# A diferencia de otros scripts del tema, aquí se crea al principio y
# los nodos y aristas se van añadiendo sobre la variable 'graph'.
# ============================================================
graph = StateGraph(State)

# ============================================================
# BLOQUE 3 — NODOS
# ------------------------------------------------------------
# Dos nodos, uno por rama. Cada uno recibe el estado y devuelve una
# ACTUALIZACIÓN PARCIAL: solo la clave 'resultado'.
# Ninguno usa 'state': el texto es fijo; lo que decide qué texto sale
# es QUÉ nodo se ejecuta, y eso lo decide decidir_rama (BLOQUE 4).
#
# add_node("Par", caso_par): registra la función con el nombre "Par".
# Ese NOMBRE (no el de la función) es el que usan las aristas y el que
# debe devolver la función de routing.
# ============================================================
# Definir los nodos del workflow
def caso_par(state):
    return {'resultado': 'El numero es par'}

def caso_impar(state):
    return {'resultado': 'El numero es impar'}

graph.add_node("Par", caso_par)
graph.add_node("Impar", caso_impar)

# ============================================================
# BLOQUE 4 — FUNCIÓN DE ROUTING
# ------------------------------------------------------------
# Una FUNCIÓN DE ROUTING (de enrutamiento) recibe el estado actual y
# devuelve el nombre del nodo al que ir a continuación. No es un nodo:
# no modifica el estado, solo decide el camino.
#
# numero % 2 es el resto de dividir entre 2: 0 si es par, 1 si es impar.
# Con negativos también funciona: -7 % 2 vale 1 en Python, así que
# -7 va a "Impar" (comprobado).
#
# Ojo: el texto devuelto debe coincidir EXACTAMENTE con un nombre de
# add_node. Si devolviera un nombre inexistente (p. ej. "Otro"), LangGraph
# solo emite un aviso ("wrote to unknown channel branch:to:Otro,
# ignoring it"), no ejecuta ningún nodo y el resultado sale sin
# 'resultado' (comprobado con un grafo de prueba).
# ============================================================
# Definir la funcion de routing para decidir la rama de ejecucion
def decidir_rama(state):
    if state["numero"] % 2 == 0:
        return "Par"
    else:
        return "Impar"
    
# ============================================================
# BLOQUE 5 — ARISTA CONDICIONAL DESDE START
# ------------------------------------------------------------
# add_conditional_edges(origen, función_de_routing): después de 'origen',
# LangGraph llama a la función con el estado y va al nodo cuyo nombre
# devuelve. Aquí el origen es START: es un PUNTO DE ENTRADA CONDICIONAL
# (el grafo empieza en un nodo u otro según la entrada).
#
#   START --decidir_rama--> "Par"   (si numero es par)
#                        └-> "Impar" (si numero es impar)
#
# Tiene un tercer parámetro opcional, path_map, que aquí no se usa: una
# lista o diccionario con los destinos posibles. Ojo: sin path_map,
# el diagrama del grafo (get_graph().draw_mermaid()) no muestra las
# aristas START -> Par / Impar (comprobado al ejecutar). Ver SUGERENCIAS.
# ============================================================
# Añadir el edge condicional al workflow
graph.add_conditional_edges(START, decidir_rama)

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
# compiled.invoke({"numero": 3}) ejecuta el grafo y devuelve el estado
# final: {'numero': 3, 'resultado': 'El numero es impar'}. Con
# ["resultado"] se imprime solo el texto (salida real):
#   El numero es impar
# Ojo: el comentario original dice "ejemplos", pero solo hay uno.
# Ojo: el código se ejecuta al importar el módulo (no hay
# if __name__ == "__main__":).
# ============================================================
# Probar el grafo con ejemplos
print(compiled.invoke({"numero": 3})["resultado"])


# ============================================================
# 💡 SUGERENCIAS (no aplicadas — el código original se respeta)
# ============================================================
# 1) Declarar los destinos posibles de la arista condicional, con
#    path_map (graph.add_conditional_edges(START, decidir_rama,
#    ["Par", "Impar"])) o anotando decidir_rama con
#    -> Literal["Par", "Impar"]. Así el diagrama del grafo muestra las
#    dos ramas, y con path_map un nombre de rama inexistente da KeyError
#    en lugar de ignorarse en silencio (ambas cosas comprobadas).
#    No lo aplico.
#
# 2) Probar varios ejemplos (por ejemplo, un número par y uno impar):
#    el comentario dice "ejemplos" y solo hay uno. No lo aplico.
#
# 3) Envolver la prueba en if __name__ == "__main__": para que no se
#    ejecute al importar el módulo. No lo aplico.
#
# 4) Comprobar que 'numero' es un entero: con 2.5 el grafo responde
#    "impar" y con "4" (texto) lanza TypeError; sin 'numero', KeyError
#    (comprobado). TypedDict no lo valida al ejecutar. No lo aplico.
#
# 5) Anotar los parámetros (state: State) para que se vea qué reciben
#    los nodos y la función de routing. No lo aplico.
#
# 6) Escribir con tilde "número" y "función" en textos y comentarios
#    (cambiaría el texto impreso). No lo aplico.
#
# Incoherencias comentarios/código: el comentario "Probar el grafo con
# ejemplos" habla en plural y solo hay un ejemplo (sugerencia 2).
