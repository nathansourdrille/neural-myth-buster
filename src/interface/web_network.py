"""Dessin du réseau NeuralMythBuster avec Plotly."""

import plotly.graph_objects as go


def build_network_figure(state: dict) -> go.Figure:
    """Dessine le graphe MLP : Input → Hidden → Output.
    Les arêtes sont colorées selon le gradient si show_gradient=True.

    :param state: dict:
    :param state: dict: 

    """
    layers = state.get("layers") or [{"neurons": state.get("neurons", [])}]
    hidden_layers = [layer.get("neurons", []) for layer in layers]
    n_layers = len(hidden_layers)

    # The last layer is the decision/output layer — drawn as the Output node
    n_hidden = max(0, n_layers - 1)  # layers drawn as regular hidden circles
    output_layer_idx = n_layers - 1  # index in state for the output layer

    # Determine number of inputs from first layer's weight count
    n_inputs = 1
    if n_layers > 0 and hidden_layers[0]:
        n_inputs = max(1, len(hidden_layers[0][0].get("weights", [1])))

    selected_layer = state.get("selected_layer", 0)
    selected_neuron = state.get("selected_neuron", 0)
    show_grad = state.get("show_gradient", False)

    x_input = 0.08
    x_output = 0.92
    if n_hidden > 0:
        hidden_x = [x_input + (i + 1) * (x_output - x_input) / (n_hidden + 1) for i in range(n_hidden)]
    else:
        hidden_x = []

    traces = []

    # Input node positions
    input_ys = _spread(n_inputs)

    # Hidden layer positions (layers 0 .. n_hidden-1)
    layer_positions = []
    for layer_idx in range(n_hidden):
        ys = _spread(max(1, len(hidden_layers[layer_idx])))
        layer_positions.append(ys)

    # Output layer neuron positions (last layer, drawn at x_output)
    output_layer = hidden_layers[output_layer_idx] if n_layers > 0 else []
    output_ys = _spread(max(1, len(output_layer)))

    # --- Edges ---
    if n_layers == 0:
        # No layers at all — just input→output line
        for iy in input_ys:
            traces.append(
                go.Scatter(
                    x=[x_input, x_output], y=[iy, 0.5],
                    mode="lines", line=dict(color="#666", width=1.2, dash="dot"),
                    hoverinfo="skip", showlegend=False,
                )
            )
    elif n_hidden == 0:
        # Only the output layer — input→output edges with gradient style
        for neuron_idx, oy in enumerate(output_ys):
            neuron = output_layer[neuron_idx] if neuron_idx < len(output_layer) else {}
            g = neuron.get("gradient") if show_grad else None
            dw_list = g.get("dW", []) if isinstance(g, dict) else []
            for src_idx, iy in enumerate(input_ys):
                grad_val = dw_list[src_idx] if src_idx < len(dw_list) else None
                color, width = _edge_style(grad_val, show_grad)
                traces.append(
                    go.Scatter(
                        x=[x_input, x_output], y=[iy, oy],
                        mode="lines", line=dict(color=color, width=width, dash="dot"),
                        hoverinfo="skip", showlegend=False,
                    )
                )
    else:
        # Input → first hidden layer
        first_ys = layer_positions[0]
        for neuron_idx, y in enumerate(first_ys):
            neuron = hidden_layers[0][neuron_idx] if neuron_idx < len(hidden_layers[0]) else {}
            g = neuron.get("gradient") if show_grad else None
            dw_list = g.get("dW", []) if isinstance(g, dict) else []
            for src_idx, iy in enumerate(input_ys):
                grad_val = dw_list[src_idx] if src_idx < len(dw_list) else None
                color, width = _edge_style(grad_val, show_grad)
                traces.append(
                    go.Scatter(
                        x=[x_input, hidden_x[0]], y=[iy, y],
                        mode="lines", line=dict(color=color, width=width, dash="dot"),
                        hoverinfo="skip", showlegend=False,
                    )
                )

        # Hidden-to-hidden edges
        for layer_idx in range(1, n_hidden):
            prev_ys = layer_positions[layer_idx - 1]
            cur_ys = layer_positions[layer_idx]
            for neuron_idx, y in enumerate(cur_ys):
                neuron = hidden_layers[layer_idx][neuron_idx] if neuron_idx < len(hidden_layers[layer_idx]) else {}
                g = neuron.get("gradient") if show_grad else None
                dw_list = g.get("dW", []) if isinstance(g, dict) else []
                for src_idx, py in enumerate(prev_ys):
                    grad_val = dw_list[src_idx] if src_idx < len(dw_list) else None
                    color, width = _edge_style(grad_val, show_grad)
                    traces.append(
                        go.Scatter(
                            x=[hidden_x[layer_idx - 1], hidden_x[layer_idx]], y=[py, y],
                            mode="lines", line=dict(color=color, width=width, dash="dot"),
                            hoverinfo="skip", showlegend=False,
                        )
                    )

        # Last hidden → Output layer edges
        last_hidden_ys = layer_positions[-1]
        for neuron_idx, oy in enumerate(output_ys):
            neuron = output_layer[neuron_idx] if neuron_idx < len(output_layer) else {}
            g = neuron.get("gradient") if show_grad else None
            dw_list = g.get("dW", []) if isinstance(g, dict) else []
            for src_idx, py in enumerate(last_hidden_ys):
                grad_val = dw_list[src_idx] if src_idx < len(dw_list) else None
                color, width = _edge_style(grad_val, show_grad)
                traces.append(
                    go.Scatter(
                        x=[hidden_x[-1], x_output], y=[py, oy],
                        mode="lines", line=dict(color=color, width=width, dash="dot"),
                        hoverinfo="skip", showlegend=False,
                    )
                )

    # --- Hidden layer neuron circles (layers 0 .. n_hidden-1) ---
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

    # --- Input nodes ---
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

    # --- Output node(s) — the actual last layer (decision layer), clickable ---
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
    """Répartit n neurones verticalement entre 0.1 et 0.9.

    :param n: int:
    :param n: int: 

    """
    if n == 1:
        return [0.5]
    return [0.1 + i * (0.8 / (n - 1)) for i in range(n)]


def _edge_style(grad_val, show_grad: bool):
    """Retourne (color, width) pour une arête selon son gradient.

    :param grad_val: param show_grad: bool:
    :param show_grad: bool: 

    """
    if not show_grad or grad_val is None:
        return "#888", 1.2

    if grad_val > 0:
        intensity = min(abs(grad_val), 1.0)
        b = int(180 + 75 * intensity)
        return f"rgb(60, 100, {b})", 1.5 + 2.5 * intensity
    elif grad_val < 0:
        intensity = min(abs(grad_val), 1.0)
        r = int(220 + 35 * intensity)
        return f"rgb({r}, 60, 60)", 1.5 + 2.5 * intensity
    else:
        # gradient = 0 : neurone saturé, pas d'indication directionnelle
        return "#555", 1.0
