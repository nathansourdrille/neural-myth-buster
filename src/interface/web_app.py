"""
NeuralMythBuster — Interface Web (Dash)
Structure graphique complète, prête à être connectée au backend.
"""

import dash
import dash_bootstrap_components as dbc
from pathlib import Path

try:
    from src.interface.web_callbacks import register_callbacks
    from src.interface.web_layout import build_layout
except ModuleNotFoundError:
    from .web_callbacks import register_callbacks
    from .web_layout import build_layout

app = dash.Dash(
    __name__,
    assets_folder=str(Path(__file__).parent / "assets"),
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap",
    ],
    title="Neural Myth Buster",
    suppress_callback_exceptions=True,
)

app.layout = build_layout()
register_callbacks(app)


if __name__ == "__main__":
    print("NeuralMythBuster — http://localhost:8050")
    app.run(host="0.0.0.0", debug=False, port=8050)
