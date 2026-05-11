"""
NeuralMythBuster — Interface Web (Dash)

Ce module initialise l'application Dash principale.
Il configure le dossier des assets, les feuilles de style externes (Bootstrap, Google Fonts)
et définit le titre de la page. Il appelle également les fonctions pour construire le layout
et enregistrer les callbacks.
"""

import dash
import dash_bootstrap_components as dbc
from pathlib import Path

# Tentative d'importation des callbacks et du layout.
# Supporte l'exécution en tant que module ou script direct.
try:
    from src.interface.web_callbacks import register_callbacks
    from src.interface.web_layout import build_layout
except ModuleNotFoundError:
    from .web_callbacks import register_callbacks
    from .web_layout import build_layout

# Initialisation de l'instance Dash
app = dash.Dash(
    __name__,
    assets_folder=str(Path(__file__).parent / "assets"),
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap",
    ],
    title="Neural Myth Buster",
    suppress_callback_exceptions=True, # Nécessaire pour les composants générés dynamiquement
)

# Construction du layout et enregistrement des interactions
app.layout = build_layout()
register_callbacks(app)


if __name__ == "__main__":
    # Point d'entrée pour le lancement local (hors Docker)
    print("NeuralMythBuster — http://localhost:8050")
    app.run(host="0.0.0.0", debug=False, port=8050)
