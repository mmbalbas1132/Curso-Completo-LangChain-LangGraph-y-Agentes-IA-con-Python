import streamlit as st
from ui.streamlit_ui import main
from dotenv import load_dotenv

# Carga las claves del .env de la raíz del curso (services/cv_evaluator.py crea ChatOpenAI).
load_dotenv()

if __name__ == "__main__":
    main()