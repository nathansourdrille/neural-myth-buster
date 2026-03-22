"""Layout principal Dash NeuralMythBuster."""

from dash import dcc, html
import plotly.graph_objects as go

from src.interface.web_components import make_loss_badge, make_weight_row
from src.interface.web_state import MOCK_STATE, DEFAULT_STATE

API_URL = "http://localhost:8000"

# def __state_initialisation():
#     res = requests.post(f"{API_URL}/network", data={
#         "layers" : [
#             {"n_in": 2, "n_out": 4, "activation": "relu"}
#         ]
#     })
#     if res["status"] == "success":
#         network_state = DEFAULT_STATE.copy()
#         mlp = res["network"]

#         network_state.set("layers", mlp["layers"])
#         print(network_state)
#     else:
#         network_state = MOCK_STATE.copy()

NETWORK_STATE = MOCK_STATE


def _initial_selected_neuron_data():
    layers = NETWORK_STATE.get("layers") or [{"neurons": NETWORK_STATE.get("neurons", [])}]
    selected_layer = max(0, min(int(NETWORK_STATE.get("selected_layer", 0)), len(layers) - 1))
    neurons = layers[selected_layer].get("neurons", [])
    if not neurons:
        return selected_layer, 0, []
    selected_neuron = max(0, min(int(NETWORK_STATE.get("selected_neuron", 0)), len(neurons) - 1))
    return selected_layer, selected_neuron, neurons[selected_neuron].get("weights", [])


def build_layout():
    selected_layer, selected_neuron, selected_weights = _initial_selected_neuron_data()

    return html.Div(
        [
            dcc.Store(id="store-state", data=NETWORK_STATE),
            dcc.Interval(id="auto-interval", interval=NETWORK_STATE["interval_ms"], n_intervals=0, disabled=True),
            html.Header(
                [
                    html.Div(
                        [
                            html.Span("⬡", style={"fontSize": "20px", "marginRight": "10px", "opacity": "0.7"}),
                            html.Span("Neural Myth Buster", style={"letterSpacing": "0.12em"}),
                        ],
                        style={"display": "flex", "alignItems": "center"},
                    ),
                    html.Div(
                        [
                            html.Span(
                                "MLP · Phase 1",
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
                        ]
                    ),
                ],
                id="header",
            ),
            html.Div(
                [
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
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span("LABEL", className="result-label"),
                                    html.Div(id="display-label", children="1", className="result-value"),
                                ],
                                className="result-card",
                            ),
                            html.Div(
                                [
                                    html.Span("LOSS", className="result-label"),
                                    html.Div(
                                        id="display-loss",
                                        children=make_loss_badge(0.003746),
                                        className="result-value-loss",
                                    ),
                                ],
                                className="result-card",
                            ),
                            html.Div(
                                [
                                    html.Span("HISTORIQUE", className="result-label"),
                                    dcc.Graph(
                                        id="loss-history-graph",
                                        config={"displayModeBar": False, "staticPlot": True},
                                        style={"height": "70px"},
                                        figure=go.Figure(
                                            data=[
                                                go.Scatter(
                                                    y=NETWORK_STATE["loss_history"],
                                                    mode="lines",
                                                    line=dict(color="#3498db", width=1.5),
                                                    fill="tozeroy",
                                                    fillcolor="rgba(52,152,219,0.08)",
                                                )
                                            ],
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
                                className="result-card",
                            ),
                            html.Div(
                                [
                                    html.Button(
                                        [html.Span("▶", style={"fontSize": "20px"})],
                                        id="btn-play",
                                        className="btn-play",
                                        title="Lancer une itération",
                                    ),
                                    html.Span(
                                        "Itération",
                                        style={
                                            "fontSize": "11px",
                                            "color": "#888",
                                            "marginTop": "4px",
                                            "fontFamily": "DM Sans",
                                        },
                                    ),
                                    html.Button("Auto: OFF", id="btn-auto", className="btn-mini"),
                                    html.Button("Reset", id="btn-reset", className="btn-mini"),
                                    html.Div(
                                        [
                                            html.Span("Vitesse", className="mini-label"),
                                            dcc.Slider(
                                                id="speed-slider",
                                                min=250,
                                                max=2000,
                                                step=50,
                                                value=NETWORK_STATE["interval_ms"],
                                                marks=None,
                                                tooltip={"placement": "top", "always_visible": False},
                                            ),
                                        ],
                                        className="speed-wrap",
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
                id="main-zone",
            ),
            html.Div(
                [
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
                    html.Div(
                        [
                            html.Div([html.Span("LAYER", className="dash-section-label")], className="dash-section-header"),
                            html.Div(
                                [
                                    html.Label("Activation :", className="dash-field-label"),
                                    dcc.Dropdown(
                                        id="select-activation",
                                        options=[
                                            {"label": "Sigmoïde", "value": "sigmoid"},
                                            {"label": "ReLU", "value": "relu"},
                                            {"label": "Tanh", "value": "tanh"},
                                        ],
                                        value="sigmoid",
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
                        ],
                        className="dash-section",
                        id="section-layer",
                    ),
                    html.Div(className="dash-separator"),
                    html.Div(
                        [
                            html.Div([html.Span("AIDE", className="dash-section-label")], className="dash-section-header"),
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
                                    html.Div(
                                        style={
                                            "flex": "1",
                                            "height": "8px",
                                            "background": "linear-gradient(to right, #e74c3c, #555, #3498db)",
                                            "borderRadius": "4px",
                                            "margin": "0 8px",
                                        }
                                    ),
                                    html.Span("+", style={"color": "#3498db", "fontFamily": "Space Mono", "fontSize": "12px"}),
                                ],
                                style={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
                            ),
                            html.Div(
                                [
                                    html.Span(
                                        "0",
                                        style={
                                            "flex": "1",
                                            "textAlign": "center",
                                            "color": "#666",
                                            "fontSize": "10px",
                                            "fontFamily": "Space Mono",
                                        },
                                    ),
                                ],
                                style={"display": "flex"},
                            ),
                            html.Div(id="gradient-info", style={"marginTop": "8px"}),
                        ],
                        className="dash-section",
                        id="section-help",
                    ),
                ],
                id="dashboard",
            ),
            html.Div(id="feedback-toast", className="feedback-toast hidden", children="Prêt"),
        ],
        id="root",
    )
