"""
Composants réutilisables pour l'interface web NeuralMythBuster.

Ce module contient des fonctions qui retournent des composants Dash (html, dcc) 
prêts à être utilisés dans le layout. Ces composants incluent les lignes de réglage 
des poids et les badges d'affichage de la perte (loss).
"""

from dash import dcc, html


def make_weight_row(idx: int, value: float, gradient: float = None, show_grad: bool = False):
    """
    Génère une ligne de réglage pour un poids : [Label] [Bouton -] [Input] [Bouton +].

    Args:
        idx (int): L'index du poids/neurone d'entrée.
        value (float): La valeur actuelle du poids.
        gradient (float, optional): La valeur du gradient associé. Defaults to None.
        show_grad (bool, optional): Indicateur pour afficher le gradient. Defaults to False.

    Returns:
        html.Div: Le composant Dash représentant la ligne.
    """

    bg = "#1e1e2e"
    border = "#444"
    text_color = "#e0e0e0"
    grad_indicator = None

    # Style dynamique basé sur le gradient
    if show_grad and gradient is not None:
        if gradient > 0:
            border = "#3498db" # Bleu pour gradient positif
            text_color = "#80d4ff"
        else:
            border = "#e74c3c" # Rouge pour gradient négatif
            text_color = "#ff8a80"

        led_color = "#3498db" if gradient > 0 else "#e74c3c"
        direction = "→ −" if gradient > 0 else "→ +"
        grad_indicator = html.Span(
            direction,
            style={
                "fontSize": "12px",
                "color": led_color,
                "marginLeft": "4px",
                "fontFamily": "Space Mono",
                "opacity": "0.9",
            },
        )

    input_label = html.Span(
        f"X{idx + 1}",
        style={
            "fontSize": "10px",
            "color": "#666",
            "fontFamily": "Space Mono",
            "minWidth": "22px",
            "textAlign": "right",
        },
    )

    return html.Div(
        [
            input_label,
            # Bouton de décrémentation
            html.Button("−", id={"type": "btn-minus", "index": idx}, n_clicks=0, className="btn-weight-adj"),
            html.Div(
                [
                    # Champ de saisie numérique
                    dcc.Input(
                        id={"type": "weight-input", "index": idx},
                        type="number",
                        value=round(value, 2),
                        step=0.01,
                        debounce=True,
                        className="weight-input",
                        style={
                            "background": "transparent",
                            "border": "none",
                            "outline": "none",
                            "width": "70px",
                            "color": text_color,
                            "fontFamily": "Space Mono",
                            "fontSize": "13px",
                        },
                    ),
                    grad_indicator,
                ],
                style={
                    "background": bg,
                    "border": f"1px solid {border}",
                    "borderRadius": "4px",
                    "padding": "4px 10px",
                    "minWidth": "100px",
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "gap": "2px",
                },
            ),
            # Bouton d'incrémentation
            html.Button("+", id={"type": "btn-plus", "index": idx}, n_clicks=0, className="btn-weight-adj"),
        ],
        style={"display": "flex", "alignItems": "center", "gap": "6px", "marginBottom": "6px"},
    )


def make_loss_badge(norm_loss: float) -> html.Div:
    """
    Génère un badge coloré affichant la valeur de la perte (loss) et une appréciation textuelle.

    Args:
        norm_loss (float): La valeur de la perte normalisée.

    Returns:
        html.Div: Le composant Dash représentant le badge.
    """
    if norm_loss is None:
        norm_loss = 0.0
    
    # Choix de la couleur et de l'étiquette en fonction de la perte
    if norm_loss < 0.01:
        color, bg = "#2ecc71", "#0d2a1a"
        grade = "Excellent"
    elif norm_loss < 0.1:
        color, bg = "#f39c12", "#2a1e0a"
        grade = "Good"
    elif norm_loss < 0.5:
        color, bg = "#e67e22", "#2a140a"
        grade = "Average"
    else:
        color, bg = "#e74c3c", "#2a0d0d"
        grade = "Bad"

    return html.Div(
        [
            html.Span(
                f"{norm_loss:.6f}",
                style={
                    "fontSize": "22px",
                    "fontFamily": "Space Mono",
                    "color": color,
                    "fontWeight": "700",
                },
            ),
            html.Span(
                grade,
                style={
                    "fontSize": "10px",
                    "color": color,
                    "background": bg,
                    "border": f"1px solid {color}",
                    "borderRadius": "3px",
                    "padding": "1px 6px",
                    "marginLeft": "8px",
                    "fontFamily": "DM Sans",
                    "opacity": "0.9",
                },
            ),
        ],
        style={"display": "flex", "alignItems": "center"},
    )
