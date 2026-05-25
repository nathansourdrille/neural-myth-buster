"""
NeuralMythBuster — Web Interface (Dash)

This module initializes the main Dash application.
It configures the assets folder, external stylesheets (Bootstrap, Google Fonts)
and sets the page title. It also calls the functions to build the layout
and register the callbacks.
"""

import dash
import dash_bootstrap_components as dbc
from pathlib import Path

# Attempt to import callbacks and layout.
# Supports execution as a module or direct script.
try:
    from src.interface.web_callbacks import register_callbacks
    from src.interface.web_layout import build_layout
except ModuleNotFoundError:
    from .web_callbacks import register_callbacks
    from .web_layout import build_layout

# Initialization of the Dash instance
app = dash.Dash(
    __name__,
    assets_folder=str(Path(__file__).parent / "assets"),
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap",
    ],
    title="Neural Myth Buster",
    suppress_callback_exceptions=True, # Necessary for dynamically generated components
)

# Build layout and register interactions
app.layout = build_layout()
register_callbacks(app)


if __name__ == "__main__":
    # Entry point for local launch (outside Docker)
    print("NeuralMythBuster — http://localhost:8050")
    app.run(host="0.0.0.0", debug=False, port=8050)
