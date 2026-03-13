import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import numpy as np

# 1. Initialisation de l'application avec un thème sombre
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])

# --- Fonctions utilitaires pour les graphiques ---
def create_dummy_network():
    """Génère un schéma simple du réseau de neurones"""
    fig = go.Figure()
    # On dessine des points pour simuler les neurones
    nodes_x = [0, 1, 1, 1, 1, 2]
    nodes_y = [0, 1.5, 0.5, -0.5, -1.5, 0]
    fig.add_trace(go.Scatter(x=nodes_x, y=nodes_y, mode='markers+text',
                             marker=dict(size=30, color='white')))
    fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig

# 2. Le LAYOUT (La structure)
app.layout = dbc.Container([
    # Header
    dbc.Row(dbc.Col(html.H1("Neural Myth Buster", className="text-center my-3 text-primary"))),

    # Zone Centrale (3 colonnes)
    dbc.Row([
        # Colonne Gauche : Paramètres Neurone
        dbc.Col([
            html.Div([
                html.H4("Neurone 3"),
                html.Label("Weights w :"),
                dbc.Input(id="weight-input", type="number", value=0.62, step=0.01, className="mb-2"),
                dbc.Button("Modifier", color="secondary", size="sm")
            ], className="p-3 bg-secondary rounded")
        ], width=3),

        # Colonne Milieu : Le Réseau
        dbc.Col([
            dcc.Graph(id='nn-graph', figure=create_dummy_network(), style={'height': '400px'})
        ], width=6),

        # Colonne Droite : Infos & Contrôles
        dbc.Col([
            html.Div([
                html.Label("Loss:"),
                html.H3(id="loss-display", children="0.003746", className="text-success"),
                hr := html.Hr(),
                dbc.Checklist(options=[{"label": "Gradient", "value": 1}], value=[1], id="switch-gradient", switch=True),
                dbc.Button("▶", color="danger", className="rounded-circle mt-3", style={"width":"60px", "height":"60px"})
            ], className="p-3 bg-secondary rounded text-center")
        ], width=3),
    ], className="mb-4"),

    # Zone Bas : Sélection Activation & Loss
    dbc.Row([
        dbc.Col([
            html.Label("Activation :"),
            dcc.Dropdown(['sigmoid', 'relu', 'tanh'], 'sigmoid', id='activation-dev')
        ], width=6),
        dbc.Col([
            html.Label("Loss Function :"),
            dcc.Dropdown(['BinaryCrossEntropy', 'MSE'], 'BinaryCrossEntropy', id='loss-dev')
        ], width=6),
    ], className="mb-5 p-3 bg-dark rounded"),

    # SECTION SCROLLABLE (Graphiques 2D masquables)
    dbc.Row(dbc.Col(dbc.Button("Afficher/Masquer Graphiques Détaillés", id="toggle-charts", color="info", className="mb-3"))),

    dbc.Collapse(
        dbc.Row([
            dbc.Col(dcc.Graph(id='graph-2d-1'), width=6),
            dbc.Col(dcc.Graph(id='graph-2d-2'), width=6),
        ]),
        id="collapse-charts",
        is_open=False,
    ),

], fluid=True)

# 3. Les CALLBACKS (L'Interactivité)

# Callback 1 : Afficher/Masquer les graphiques du bas
@app.callback(
    Output("collapse-charts", "is_open"),
    [Input("toggle-charts", "n_clicks")],
    [State("collapse-charts", "is_open")]
)
def toggle_extra_charts(n, is_open):
    if n:
        return not is_open
    return is_open

# Callback 2 : Mettre à jour la "Loss" quand on change un poids (Simulation)
@app.callback(
    Output("loss-display", "children"),
    Input("weight-input", "value")
)
def update_loss(weight_value):
    # Ici, tu brancherais ton vrai moteur de calcul Numpy
    new_loss = abs(weight_value * 0.005)
    return f"{new_loss:.6f}"

# Callback 3 : Générer des graphiques 2D quand on ouvre la section
@app.callback(
    [Output("graph-2d-1", "figure"), Output("graph-2d-2", "figure")],
    Input("collapse-charts", "is_open")
)
def update_bottom_graphs(is_open):
    # On crée des courbes sinusoïdales simples pour l'exemple
    x = np.linspace(0, 10, 100)
    fig1 = go.Figure(data=go.Scatter(x=x, y=np.sin(x), title="Frontière de décision"))
    fig2 = go.Figure(data=go.Scatter(x=x, y=np.cos(x), title="Évolution des Gradients"))
    fig1.update_layout(template="plotly_dark")
    fig2.update_layout(template="plotly_dark")
    return fig1, fig2

if __name__ == '__main__':
    app.run(debug=True)