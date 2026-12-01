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
def caso_par(state: State) -> dict:
    return {'resultado': 'El número es par'}

def caso_impar(state: State) -> dict:
    return {'resultado': 'El número es impar'}

graph.add_node("Par", caso_par)
graph.add_node("Impar", caso_impar)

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

# Añadir el edge condicional al workflow
# path_map ["Par", "Impar"]: destinos posibles (el diagrama los dibuja y un nombre erróneo da KeyError).
graph.add_conditional_edges(START, decidir_rama, ["Par", "Impar"])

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
