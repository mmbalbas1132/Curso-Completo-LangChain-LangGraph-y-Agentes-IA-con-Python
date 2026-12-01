# ==============================================================================
# modulos_limpios.py — hace que los archivos numerados se importen entre sí
# ==============================================================================
# Problema: los archivos de estudio se llaman "1.1_config_limpio.py", "1.3_rag_system_limpio.py",
# etc. En Python un módulo cuyo nombre empieza por un número y contiene un punto NO se puede
# importar con "import" / "from ... import" (el punto se interpreta como separador de paquetes).
#
# Solución: este archivo registra un "buscador de módulos" que traduce los nombres que usa el
# código (config, setup_rag, rag_system, graph) a los archivos numerados _limpio:
#
#     config      -> 1.1_config_limpio.py
#     setup_rag   -> 1.2_setup_rag_limpio.py
#     rag_system  -> 1.3_rag_system_limpio.py
#     graph       -> 1.4_graph_limpio.py
#
# Así el código de 1.2 a 1.5 conserva "from config import ...", "from rag_system import ...",
# etc., pero lo que se importa SIEMPRE son las versiones _limpio (mejoradas).
# Solo hay que escribir "import modulos_limpios" ANTES de esas líneas.
#
# Los archivos sin número (config.py, setup_rag.py, rag_system.py, graph.py, app.py) son los
# originales: no usan este archivo y se importan entre sí de la forma normal.
# ==============================================================================
import sys
from importlib.abc import MetaPathFinder
from importlib.util import spec_from_file_location
from pathlib import Path

CARPETA = Path(__file__).resolve().parent

EQUIVALENCIAS = {
    "config": "1.1_config_limpio.py",
    "setup_rag": "1.2_setup_rag_limpio.py",
    "rag_system": "1.3_rag_system_limpio.py",
    "graph": "1.4_graph_limpio.py",
}


class BuscadorLimpios(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        archivo = EQUIVALENCIAS.get(fullname)
        if archivo is None:
            return None
        return spec_from_file_location(fullname, CARPETA / archivo)


# Se coloca el primero de la lista para que tenga prioridad sobre config.py, setup_rag.py,
# rag_system.py y graph.py (los originales, en la misma carpeta). Solo se registra una vez.
if not any(isinstance(b, BuscadorLimpios) for b in sys.meta_path):
    sys.meta_path.insert(0, BuscadorLimpios())
