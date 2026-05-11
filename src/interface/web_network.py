"""
Dessin du réseau de neurones (MLP) avec Plotly.

Ce module contient la logique pour générer une figure Plotly représentant
le perceptron multicouche. Il gère le placement des neurones (entrées, cachés, sorties)
et le tracé des connexions (arêtes), avec une coloration dynamique basée sur les gradients.
"""

import plotly.graph_objects as go


def build_network_figure(state: dict) -> go.Figure:
    """
    Construit la figure Plotly représentant le MLP.

    L'architecture est déduite de l'état (state) fourni. Les neurones sont disposés
    en colonnes (Input → Hidden → Output). Les arêtes entre les neurones sont tracées
    et peuvent être colorées selon les gradients si `show_gradient` est activé dans l'état.

    Args:
        state (dict): L'état actuel de l'application contenant les données du réseau.

    Returns:
        go.Figure: Une instance de figure Plotly prête à être affichée.
    """
    layers = state.get("layers") or [{"neurons": state.get("neurons", [])}]
    hidden_layers = [layer.get("neurons", []) for layer in layers]
    n_layers = len(hidden_layers)

    # La dernière couche est considérée comme la couche de sortie.
    n_hidden = max(0, n_layers - 1)
    output_layer_idx = n_layers - 1

    # Détermine le nombre d'entrées à partir des poids du premier neurone de la première couche.
    n_inputs = 1
    if n_layers > 0 and hidden_layers[0]:
        n_inputs = max(1, len(hidden_layers[0][0].get("weights", [1])))

    selected_layer = state.get("selected_layer", 0)
    selected_neuron = state.get("selected_neuron", 0)
    show_grad = state.get("show_gradient", False)

    # Positions horizontales des colonnes
    x_input = 0.08
    x_output = 0.92
    if n_hidden > 0:
        hidden_x = [x_input + (i + 1) * (x_output - x_input) / (n_hidden + 1) for i in range(n_hidden)]
    else:
        hidden_x = []

    traces = []

    # Calcul des positions verticales pour chaque type de couche
    input_ys = _spread(n_inputs)

    layer_positions = []
    for layer_idx in range(n_hidden):
        ys = _spread(max(1, len(hidden_layers[layer_idx])))
        layer_positions.append(ys)

    output_layer = hidden_layers[output_layer_idx] if n_layers > 0 else []
    output_ys = _spread(max(1, len(output_layer)))

    # --- Tracé des arêtes (connexions) ---
    if n_layers == 0:
        # Aucun réseau configuré : ligne pointillée par défaut
        for iy in input_ys:
            traces.append(
                go.Scatter(
                    x=[x_input, x_output], y=[iy, 0.5],
                    mode="lines", line=dict(color="#666", width=1.2, dash="dot"),
                    hoverinfo="skip", showlegend=False,
                )
            )
    elif n_hidden == 0:
        # Uniquement la couche de sortie
        for neuron_idx, oy in enumerate(output_ys):
            neuron = output_layer[neuron_idx] if neuron_idx < len(output_layer) else {}
            weights = neuron.get("weights", [])
            g_data = neuron.get("gradient") if show_grad else None
            dw_list = g_data.get("dW", []) if isinstance(g_data, dict) else []
            
            for src_idx, iy in enumerate(input_ys):
                w = weights[src_idx] if src_idx < len(weights) else None
                g = dw_list[src_idx] if src_idx < len(dw_list) else None
                color, width = _edge_style(w, g, show_grad)
                traces.append(
                    go.Scatter(
                        x=[x_input, x_output], y=[iy, oy],
                        mode="lines", line=dict(color=color, width=width),
                        hoverinfo="skip", showlegend=False,
                    )
                )
    else:
        # Entrées → Première couche cachée
        first_ys = layer_positions[0]
        for neuron_idx, y in enumerate(first_ys):
            neuron = hidden_layers[0][neuron_idx] if neuron_idx < len(hidden_layers[0]) else {}
            weights = neuron.get("weights", [])
            g_data = neuron.get("gradient") if show_grad else None
            dw_list = g_data.get("dW", []) if isinstance(g_data, dict) else []
            
            for src_idx, iy in enumerate(input_ys):
                w = weights[src_idx] if src_idx < len(weights) else None
                g = dw_list[src_idx] if src_idx < len(dw_list) else None
                color, width = _edge_style(w, g, show_grad)
                traces.append(
                    go.Scatter(
                        x=[x_input, hidden_x[0]], y=[iy, y],
                        mode="lines", line=dict(color=color, width=width),
                        hoverinfo="skip", showlegend=False,
                    )
                )

        # Couche cachée → Couche cachée suivante
        for layer_idx in range(1, n_hidden):
            prev_ys = layer_positions[layer_idx - 1]
            cur_ys = layer_positions[layer_idx]
            for neuron_idx, y in enumerate(cur_ys):
                neuron = hidden_layers[layer_idx][neuron_idx] if neuron_idx < len(hidden_layers[layer_idx]) else {}
                weights = neuron.get("weights", [])
                g_data = neuron.get("gradient") if show_grad else None
                dw_list = g_data.get("dW", []) if isinstance(g_data, dict) else []
                
                for src_idx, py in enumerate(prev_ys):
                    w = weights[src_idx] if src_idx < len(weights) else None
                    g = dw_list[src_idx] if src_idx < len(dw_list) else None
                    color, width = _edge_style(w, g, show_grad)
                    traces.append(
                        go.Scatter(
                            x=[hidden_x[layer_idx - 1], hidden_x[layer_idx]], y=[py, y],
                            mode="lines", line=dict(color=color, width=width),
                            hoverinfo="skip", showlegend=False,
                        )
                    )

        # Dernière couche cachée → Couche de sortie
        last_hidden_ys = layer_positions[-1]
        for neuron_idx, oy in enumerate(output_ys):
            neuron = output_layer[neuron_idx] if neuron_idx < len(output_layer) else {}
            weights = neuron.get("weights", [])
            g_data = neuron.get("gradient") if show_grad else None
            dw_list = g_data.get("dW", []) if isinstance(g_data, dict) else []
            
            for src_idx, py in enumerate(last_hidden_ys):
                w = weights[src_idx] if src_idx < len(weights) else None
                g = dw_list[src_idx] if src_idx < len(dw_list) else None
                color, width = _edge_style(w, g, show_grad)
                traces.append(
                    go.Scatter(
                        x=[hidden_x[-1], x_output], y=[py, oy],
                        mode="lines", line=dict(color=color, width=width),
                        hoverinfo="skip", showlegend=False,
                    )
                )

    # --- Cercles représentants les neurones des couches cachées ---
    for layer_idx in range(n_hidden):
        neurons = hidden_layers[layer_idx]
        ys = layer_positions[layer_idx]
        for neuron_idx, y in enumerate(ys):
            sel = layer_idx == selected_layer and neuron_idx == selected_neuron
            traces.append(
                go.Scatter(
                    x=[hidden_x[layer_idx]], y=[y],
                    mode="markers+text",
                    marker=dict(
                        size=28 if sel else 22,
                        color="#ffd166" if sel else "#f0f0f0",
                        line=dict(color="#ffd166" if sel else "#999", width=3 if sel else 1),
                    ),
                    text=[f"N{neuron_idx + 1}"],
                    textposition="middle center",
                    textfont=dict(size=9, color="#222", family="Space Mono"),
                    customdata=[{"layer": layer_idx, "neuron": neuron_idx}],
                    hovertemplate=f"<b>Couche {layer_idx + 1} · Neurone {neuron_idx + 1}</b><br>Cliquer pour sélectionner<extra></extra>",
                    showlegend=False,
                )
            )

    # --- Noeuds d'entrée ---
    for i, iy in enumerate(input_ys):
        label = f"X{i+1}" if n_inputs > 1 else "INPUT<br>(X)"
        traces.append(
            go.Scatter(
                x=[x_input], y=[iy],
                mode="markers+text",
                marker=dict(size=30 if n_inputs > 1 else 36, color="#2ecc71", symbol="circle", line=dict(color="#27ae60", width=2)),
                text=[label],
                textposition="middle center",
                textfont=dict(size=8, color="white", family="Space Mono, monospace"),
                hoverinfo="skip", showlegend=False,
            )
        )

    # --- Noeuds de sortie (cliquables) ---
    for neuron_idx, oy in enumerate(output_ys):
        sel = output_layer_idx == selected_layer and neuron_idx == selected_neuron
        label = f"Output\n(Y{neuron_idx+1})" if len(output_ys) > 1 else "Output\n(Y)"
        traces.append(
            go.Scatter(
                x=[x_output], y=[oy],
                mode="markers+text",
                marker=dict(
                    size=34 if sel else 32,
                    color="#ffd166" if sel else "#e8e8e8",
                    line=dict(color="#ffd166" if sel else "#aaa", width=3 if sel else 1.5),
                ),
                text=[label],
                textposition="middle center",
                textfont=dict(size=8, color="#222" if not sel else "#333", family="DM Sans"),
                customdata=[{"layer": output_layer_idx, "neuron": neuron_idx}],
                hovertemplate=f"<b>Sortie · Neurone {neuron_idx + 1}</b><br>Cliquer pour sélectionner<extra></extra>",
                showlegend=False,
            )
        )

    # Configuration du layout de la figure Plotly
    layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False, range=[-0.02, 1.02], fixedrange=True),
        yaxis=dict(visible=False, range=[-0.05, 1.05], fixedrange=True),
        hovermode="closest",
        dragmode=False,
    )

    return go.Figure(data=traces, layout=layout)


def _spread(n: int) -> list:
    """
    Répartit n points verticalement entre 0.1 et 0.9.

    Args:
        n (int): Nombre de points (neurones) à répartir.

    Returns:
        list: Liste des coordonnées y.
    """
    if n == 1:
        return [0.5]
    return [0.1 + i * (0.8 / (n - 1)) for i in range(n)]


def _edge_style(weight, gradient=None, show_gradient: bool = False):
    """
    Détermine le style d'une arête.
    - Si show_gradient est OFF : style simple (gris, fin).
    - Si show_gradient est ON : épaisseur basée sur le POIDS et couleur basée sur le GRADIENT.
    """
    if not show_gradient:
        return "rgba(100, 100, 100, 0.3)", 0.8

    if weight is None:
        return "#444", 0.8

    # Épaisseur basée sur le poids (structure du réseau)
    # On utilise une échelle plus large [0.6 à 6.0] et une légère courbe pour accentuer les poids forts
    w_intensity = min(abs(weight), 1.5) / 1.5
    width = 0.6 + 5.4 * (w_intensity ** 1.2)

    if gradient is not None:
        # Couleur basée sur le gradient (direction de l'apprentissage)
        g_intensity = min(abs(gradient), 1.0)
        if gradient > 0:
            return f"rgba(52, 152, 219, {0.4 + 0.6 * g_intensity})", width
        else:
            return f"rgba(231, 76, 60, {0.4 + 0.6 * g_intensity})", width
    else:
        return "rgba(150, 150, 150, 0.4)", width
