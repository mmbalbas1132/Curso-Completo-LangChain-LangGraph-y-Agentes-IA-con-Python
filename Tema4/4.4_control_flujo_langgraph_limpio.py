from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# Definir el estado
class State(TypedDict):
    numero: int
    resultado: str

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

# Definir la funcion de routing para decidir la rama de ejecucion
def decidir_rama(state):
    # Devuelve el NOMBRE del nodo siguiente (debe coincidir con el de add_node).
    if state["numero"] % 2 == 0:
        return "Par"
    else:
        return "Impar"
    
# Añadir el edge condicional al workflow
# Arista condicional desde START: decidir_rama elige el primer nodo según el estado.
graph.add_conditional_edges(START, decidir_rama)

# Conectar ambos casos al final
graph.add_edge("Par", END)
graph.add_edge("Impar", END)

compiled = graph.compile()

# Probar el grafo con ejemplos
# invoke devuelve el estado final; con 3 imprime 'El numero es impar'.
print(compiled.invoke({"numero": 3})["resultado"])
