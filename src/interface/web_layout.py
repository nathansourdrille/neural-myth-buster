"""
Layout principal de l'interface Dash NeuralMythBuster.

Ce module définit l'arborescence des composants HTML et Dash qui constituent
l'interface utilisateur. Il organise la page en plusieurs zones :
- Header : Titre et informations générales.
- Main Zone : Contenant le graphe du réseau (Plotly) et le tableau de bord (Dashboard).
- Results Panel : Affichage des résultats (loss, labels, historique, dataset).
- Modal : Fenêtre surgissante pour l'historique des poids.
"""

from dash import dcc, html
import plotly.graph_objects as go

try:
    from src.interface.web_components import make_loss_badge, make_weight_row
    from src.interface.web_state import init_state, ACTIVATION_OPTIONS
except ModuleNotFoundError:
    from .web_components import make_loss_badge, make_weight_row
    from .web_state import init_state, ACTIVATION_OPTIONS


def _initial_selected_neuron_data(initial_state: dict):
    """
    Extrait les données du neurone sélectionné par défaut au démarrage.

    Args:
        initial_state (dict): L'état initial de l'application.

    Returns:
        tuple: (index_couche, index_neurone, liste_poids)
    """
    layers = initial_state.get("layers") or [{"neurons": initial_state.get("neurons", [])}]
    selected_layer = max(0, min(int(initial_state.get("selected_layer", 0)), len(layers) - 1))
    neurons = layers[selected_layer].get("neurons", [])
    if not neurons:
        return selected_layer, 0, []
    selected_neuron = max(0, min(int(initial_state.get("selected_neuron", 0)), len(neurons) - 1))
    return selected_layer, selected_neuron, neurons[selected_neuron].get("weights", [])


def build_layout():
    """
    Construit et retourne le layout complet de l'application Dash.

    Returns:
        html.Div: Le composant racine de l'interface.
    """
    initial_state = init_state()
    selected_layer, selected_neuron, selected_weights = _initial_selected_neuron_data(initial_state)

    layers = initial_state.get("layers", [])
    initial_activation = "sigmoid"
    if selected_layer < len(layers):
        initial_activation = layers[selected_layer].get("activation", "sigmoid").lower()

    return html.Div(
        [
            # Stockage de l'état côté client
            dcc.Store(id="store-state", data=initial_state),

            # ---- Header ----
            html.Header(
                [
                    html.Div(
                        [
                            
                            html.Span("Neural Myth Buster", style={"letterSpacing": "0.12em"}),
                            html.Div(id="feedback-toast", className="feedback-toast", children="Ready"),
                        ],
                        style={"display": "flex", "flexDirection": "column"},
                    ),
                    html.Div(
                        [
                            html.Span(
                                "v1.0",
                                style={
                                    "fontSize": "11px",
                                    "fontFamily": "Space Mono",
                                    "color": "#888",
                                    "background": "#1a1a2e",
                                    "padding": "3px 10px",
                                    "borderRadius": "3px",
                                    "border": "1px solid #333",
                                },
                            ),
                            html.Button(
                                "Weight Matrix History",
                                id="btn-weight-history",
                                className="btn-mini btn-history",
                                title="Check Weight Matrix History",
                                style={"marginLeft": "12px"},
                            ),
                        ],
                        style={"display": "flex", "alignItems": "center"},
                    ),
                ],
                id="header",
            ),

            # ---- Zone principale : left-area + panel-results ----
            html.Div(
                [
                    # Gauche : graphe réseau + dashboard
                    html.Div(
                        [
                            # Panneau d'affichage du réseau (Plotly)
                            html.Div(
                                [
                                    dcc.Loading(
                                        type="dot",
                                        color="#3498db",
                                        children=dcc.Graph(
                                            id="network-graph",
                                            config={"displayModeBar": False, "staticPlot": False},
                                            style={"height": "100%", "width": "100%"},
                                        ),
                                    ),
                                ],
                                id="panel-network",
                            ),
                            # Tableau de bord (Dashboard) pour l'édition du réseau
                            html.Div(
                                [
                                    # Section Neurone : réglage des poids
                                    html.Div(
                                        [
                                            html.Div(
                                                [
                                                    html.Span("NEURONE", className="dash-section-label"),
                                                    html.Span(
                                                        id="neuron-title",
                                                        children=f"L{selected_layer + 1} · N{selected_neuron + 1}",
                                                        className="dash-section-number",
                                                    ),
                                                ],
                                                className="dash-section-header",
                                            ),
                                            html.Div(
                                                [
                                                    html.Span(
                                                        "Weights  w :",
                                                        style={
                                                            "color": "#aaa",
                                                            "fontSize": "12px",
                                                            "fontFamily": "DM Sans",
                                                            "marginBottom": "8px",
                                                            "display": "block",
                                                        },
                                                    ),
                                                    html.Div(
                                                        id="weights-container",
                                                        children=[make_weight_row(i, w) for i, w in enumerate(selected_weights)],
                                                    ),
                                                ]
                                            ),
                                        ],
                                        className="dash-section",
                                        id="section-neuron",
                                    ),
                                    html.Div(className="dash-separator"),
                                    # Section Layer : activation et fonctions de perte
                                    html.Div(
                                        [
                                            html.Div([html.Span("LAYER", className="dash-section-label")], className="dash-section-header"),
                                            html.Div(
                                                [
                                                    html.Label("Activation :", className="dash-field-label"),
                                                    dcc.Dropdown(
                                                        id="select-activation",
                                                        options=[
                                                            {"label": "Sigmoid", "value": "sigmoid"},
                                                            {"label": "ReLU", "value": "relu"},
                                                            {"label": "Tanh", "value": "tanh"},
                                                        ],
                                                        value=initial_activation,
                                                        clearable=False,
                                                        className="dash-dropdown",
                                                    ),
                                                ],
                                                className="dash-field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Loss Function :", className="dash-field-label"),
                                                    dcc.Dropdown(
                                                        id="select-loss",
                                                        options=[
                                                            {"label": "Binary Cross-Entropy", "value": "BinaryCrossEntropy"},
                                                            {"label": "MSE", "value": "MSE"},
                                                        ],
                                                        value="BinaryCrossEntropy",
                                                        clearable=False,
                                                        className="dash-dropdown",
                                                    ),
                                                ],
                                                className="dash-field",
                                            ),
                                            # Architecture modification buttons
                                            html.Div(
                                                [
                                                    html.Button("➕ Neuron", id="btn-add-neuron", className="btn-mini", title="Add a neuron"),
                                                    html.Button("➖ Neuron", id="btn-remove-neuron", className="btn-mini", title="Remove the selected neuron"),
                                                ],
                                                style={"display": "flex", "gap": "8px", "marginTop": "12px"},
                                            ),
                                            html.Div(
                                                [
                                                    html.Button("➕ Layer", id="btn-add-layer", className="btn-mini", title="Add a layer"),
                                                    html.Button("➖ Layer", id="btn-remove-layer", className="btn-mini", title="Remove the selected layer"),
                                                ],
                                                style={"display": "flex", "gap": "8px", "marginTop": "8px"},
                                            ),
                                        ],
                                        className="dash-section",
                                        id="section-layer",
                                    ),
                                    html.Div(className="dash-separator"),
                                    # Section Aide / Gradient
                                    html.Div(
                                        [
                                            html.Div([html.Span("Show gradients", className="dash-section-label")], className="dash-section-header"),
                                            html.Div(
                                                [
                                                    dcc.Checklist(
                                                        id="toggle-gradient",
                                                        options=[{"label": " Gradient", "value": "show"}],
                                                        value=["show"],
                                                        className="gradient-toggle",
                                                        inputStyle={"accentColor": "#3498db"},
                                                        labelStyle={
                                                            "color": "#ccc",
                                                            "fontSize": "13px",
                                                            "fontFamily": "DM Sans",
                                                            "cursor": "pointer",
                                                        },
                                                    ),
                                                ],
                                                style={"marginBottom": "12px"},
                                            ),
                                            html.Div(
                                                [
                                                    html.Span("−", style={"color": "#e74c3c", "fontFamily": "Space Mono", "fontSize": "12px"}),
                                                    html.Div(style={"flex": "1", "height": "8px", "background": "linear-gradient(to right, #e74c3c, #555, #3498db)", "borderRadius": "4px", "margin": "0 8px"}),
                                                    html.Span("+", style={"color": "#3498db", "fontFamily": "Space Mono", "fontSize": "12px"}),
                                                ],
                                                style={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
                                            ),
                                            html.Div(id="gradient-info", style={"marginTop": "8px"}),
                                        ],
                                        className="dash-section",
                                        id="section-help",
                                    ),
                                ],
                                id="dashboard",
                            ),
                        ],
                        id="left-area",
                    ),

                    # Droite : panel résultats (pleine hauteur)
                    html.Div(
                        [
                            # Carte Label
                            html.Div(
                                [
                                    html.Span("LABEL", className="result-label"),
                                    html.Div(id="display-label", className="result-value"),
                                ],
                                className="result-card",
                            ),
                            # Carte Loss
                            html.Div(
                                [
                                    html.Span("LOSS", className="result-label"),
                                    html.Div(
                                        id="display-loss",
                                        children=make_loss_badge(initial_state.get("norm_loss")),
                                        className="result-value-loss",
                                    ),
                                ],
                                className="result-card",
                            ),
                            # Carte Validation Loss
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span("VAL LOSS", className="result-label"),
                                            html.Button(
                                                "👁",
                                                id="btn-toggle-val-loss",
                                                className="btn-toggle-val",
                                                title="Show / Hide validation loss",
                                                n_clicks=0,
                                            ),
                                        ],
                                        style={"display": "flex", "alignItems": "center", "justifyContent": "space-between"},
                                    ),
                                    html.Div(
                                        id="display-val-loss",
                                        children=make_loss_badge(None),
                                        className="result-value-loss",
                                    ),
                                ],
                                id="val-loss-container",
                                className="result-card",
                            ),
                            # Graphique de l'historique de la perte
                            html.Div(
                                [
                                    html.Span("LOSS HISTORY", className="result-label"),
                                    dcc.Graph(
                                        id="loss-history-graph",
                                        config={"displayModeBar": False, "staticPlot": False, "scrollZoom": True},
                                        style={"height": "70px"},
                                        figure=go.Figure(
                                            data=[go.Scatter(
                                                y=initial_state["loss_history"],
                                                mode="lines",
                                                line=dict(color="#3498db", width=1.5),
                                                fill="tozeroy",
                                                fillcolor="rgba(52,152,219,0.08)",
                                            )],
                                            layout=go.Layout(
                                                paper_bgcolor="rgba(0,0,0,0)",
                                                plot_bgcolor="rgba(0,0,0,0)",
                                                margin=dict(l=4, r=4, t=4, b=4),
                                                xaxis=dict(visible=False, fixedrange=True),
                                                yaxis=dict(visible=False, fixedrange=True),
                                            ),
                                        ),
                                    ),
                                ],
                                id="loss-history-card",
                                className="result-card",
                            ),
                            # Visualisation du dataset
                            html.Div(
                                [
                                    html.Span("2 MOONS", id="dataset-graph-label", className="result-label"),
                                    dcc.Graph(
                                        id="moons-graph",
                                        config={"displayModeBar": False, "staticPlot": False, "scrollZoom": True},
                                        style={"height": "190px", "width": "100%"},
                                        figure=go.Figure(
                                            layout=go.Layout(
                                                paper_bgcolor="rgba(0,0,0,0)",
                                                plot_bgcolor="rgba(10,10,20,0.6)",
                                                margin=dict(l=0, r=0, t=0, b=0),
                                                xaxis=dict(visible=False, fixedrange=True),
                                                yaxis=dict(visible=False, fixedrange=True, scaleanchor="x"),
                                                showlegend=False,
                                            )
                                        ),
                                    ),
                                ],
                                id="moons-card",
                                className="result-card",
                                style={"padding": "6px 4px"},
                            ),
                            # Contrôles d'exécution (Forward, Reset, Dataset)
                            html.Div(
                                [
                                    html.Button(
                                        [html.Span("▶", style={"fontSize": "20px"})],
                                        id="btn-play",
                                        className="btn-play",
                                        title="Lancer un forward pass",
                                    ),
                                    html.Span(
                                        "Forward",
                                        style={"fontSize": "11px", "color": "#888", "marginTop": "4px", "fontFamily": "DM Sans"},
                                    ),
                                    html.Button("Next Point ", id="btn-next-point", className="btn-mini", title="Passer au point suivant"),
                                    html.Button("Reset", id="btn-reset", className="btn-mini"),
                                    html.Div(
                                        [
                                            dcc.Dropdown(
                                                id="select-dataset",
                                                options=[
                                                    {"label": "Moons", "value": "moons"},
                                                    {"label": "Blobs", "value": "blobs"},
                                                    {"label": "California Housing", "value": "california"},
                                                ],
                                                value="moons",
                                                clearable=False,
                                                className="dash-dropdown",
                                                style={"width": "120px", "fontSize": "11px"},
                                            ),
                                            html.Button("Generate", id="btn-gen-dataset", className="btn-mini", title="Générer le dataset sélectionné"),
                                        ],
                                        style={"display": "flex", "gap": "4px", "alignItems": "center", "marginTop": "4px"},
                                    ),
                                ],
                                style={
                                    "display": "flex",
                                    "flexDirection": "column",
                                    "alignItems": "center",
                                    "marginTop": "auto",
                                    "paddingTop": "12px",
                                },
                            ),
                        ],
                        id="panel-results",
                    ),
                ],
                id="content-area",
            ),


            # ---- Modal historique des poids ----
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span("Weight Matrix History", style={"fontFamily": "Space Mono", "fontSize": "13px", "fontWeight": "700", "color": "#c8c8e8", "letterSpacing": "0.08em"}),
                                        ],
                                        style={"display": "flex", "alignItems": "center"},
                                    ),
                                    html.Button("✕", id="btn-close-weight-modal", className="btn-modal-close", title="Close"),
                                ],
                                className="weight-modal-header",
                            ),
                            html.Div(id="weight-modal-step-info", className="weight-modal-step-info", children="No iterations performed yet."),
                            html.Div(
                                [
                                    dcc.Slider(
                                        id="weight-history-slider",
                                        min=1, max=1, step=1, value=1, marks={},
                                        tooltip={"placement": "bottom", "always_visible": False},
                                    )
                                ],
                                style={"padding": "0 16px 16px", "color" : "#000"},
                            ),
                            dcc.Graph(
                                id="weight-history-moons-graph",
                                config={
                                    "displayModeBar": True,
                                    "staticPlot": False,
                                    "scrollZoom": True,
                                    "modeBarButtonsToRemove": ["select2d", "lasso2d", "zoom2d", "resetScale2d"],
                                    "displaylogo": False
                                },
                                style={"width": "100%", "height": "260px"},
                            ),
                            dcc.Graph(
                                id="weight-history-graph",
                                config={
                                    "displayModeBar": False,
                                    "staticPlot": False,
                                    "scrollZoom": False,
                                },
                                style={"width": "100%"},
                            ),
                        ],
                        className="weight-modal-box",
                    ),
                ],
                id="weight-history-modal",
                className="weight-modal-overlay hidden",
            ),

            # ---- Modal Visualisation Dataset ----
            html.Div(
                [
                    html.Div(
                        [
                            # Header de la modale
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span("Dataset view", style={"fontFamily": "Space Mono", "fontSize": "14px", "fontWeight": "700", "color": "#c8c8e8", "letterSpacing": "0.08em"}),
                                        ],
                                        style={"display": "flex", "alignItems": "center"},
                                    ),
                                    html.Div(
                                        [
                                            html.Button("✕", id="btn-close-dataset-modal", className="btn-modal-close", title="Close"),
                                        ],
                                        style={"display": "flex", "alignItems": "center"},
                                    ),
                                ],
                                className="dataset-modal-header",
                            ),
                            # Zone du graphique (remplit l'espace restant)
                            html.Div(
                                [
                                    dcc.Graph(
                                        id="modal-dataset-graph",
                                        config={
                                            "displayModeBar": True,
                                            "scrollZoom": True,
                                            "modeBarButtonsToRemove": ["select2d", "lasso2d", "zoom2d", "resetScale2d"],
                                            "displaylogo": False
                                        },
                                        style={"height": "100%", "width": "100%"},
                                    ),
                                ],
                                style={"flex": "1", "background": "#0a0a14", "position": "relative"},
                            ),
                        ],
                        className="dataset-modal-box",
                    ),
                ],
                id="dataset-modal",
                className="dataset-modal-overlay hidden",
            ),

            # ---- Modal Historique de la Perte (Loss) ----
            html.Div(
                [
                    html.Div(
                        [
                            # Header de la modale
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span("Loss Evolution History", style={"fontFamily": "Space Mono", "fontSize": "14px", "fontWeight": "700", "color": "#c8c8e8", "letterSpacing": "0.08em"}),
                                        ],
                                        style={"display": "flex", "alignItems": "center"},
                                    ),
                                    html.Div(
                                        [
                                            html.Button("✕", id="btn-close-loss-modal", className="btn-modal-close", title="Close"),
                                        ],
                                        style={"display": "flex", "alignItems": "center"},
                                    ),
                                ],
                                className="dataset-modal-header",
                            ),
                            # Zone du graphique
                            html.Div(
                                [
                                    dcc.Graph(
                                        id="modal-loss-graph",
                                        config={
                                            "displayModeBar": True,
                                            "scrollZoom": False,
                                            "displaylogo": False,
                                            "modeBarButtonsToRemove": ["select2d", "lasso2d", "resetScale2d", "zoom2d"]
                                        },
                                        style={"height": "100%", "width": "100%"},
                                    ),
                                ],
                                style={"flex": "1", "background": "#0a0a14", "position": "relative"},
                            ),
                        ],
                        className="dataset-modal-box",
                    ),
                ],
                id="loss-modal",
                className="dataset-modal-overlay hidden",
            ),
        ],
        id="root",
    )
