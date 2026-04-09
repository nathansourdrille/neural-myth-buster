"""Dessin du réseau NeuralMythBuster avec Plotly."""

import plotly.graph_objects as go


def build_network_figure(state: dict) -> go.Figure:
    """
    Dessine le graphe MLP : Input → Hidden → Output.
    Les arêtes sont colorées selon le gradient si show_gradient=True.
    """
    layers = state.get("layers") or [{"neurons": state.get("neurons", [])}]
    hidden_layers = [layer.get("neurons", []) for layer in layers]
    n_layers = len(hidden_layers)

    # Determine number of inputs from first layer's weight count
    n_inputs = 1
    if n_layers > 0 and hidden_layers[0]:
        n_inputs = max(1, len(hidden_layers[0][0].get("weights", [1])))

    selected_layer = state.get("selected_layer", 0)
    selected_neuron = state.get("selected_neuron", 0)
    show_grad = state.get("show_gradient", False)

    x_input = 0.08
    x_output = 0.92
    if n_layers > 0:
        hidden_x = [x_input + (i + 1) * (x_output - x_input) / (n_layers + 1) for i in range(n_layers)]
    else:
        hidden_x = []

    traces = []

    # Input node positions
    input_ys = _spread(n_inputs)

    layer_positions = []
    for layer_idx, neurons in enumerate(hidden_layers):
        ys = _spread(max(1, len(neurons)))
        layer_positions.append(ys)

    if n_layers == 0:
        for iy in input_ys:
            traces.append(
                go.Scatter(
                    x=[x_input, x_output],
                    y=[iy, 0.5],
                    mode="lines",
                    line=dict(color="#666", width=1.2, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
    else:
        # Input → Layer 0 edges (one per input×neuron pair)
        first_ys = layer_positions[0]
        for neuron_idx, y in enumerate(first_ys):
            grad_val = None
            neuron = hidden_layers[0][neuron_idx] if neuron_idx < len(hidden_layers[0]) else {}
            if show_grad and neuron.get("gradient") is not None:
                g = neuron["gradient"]
                grad_val = g.get("db", 0) if isinstance(g, dict) else g
            color, width = _edge_style(grad_val, show_grad)
            for iy in input_ys:
                traces.append(
                    go.Scatter(
                        x=[x_input, hidden_x[0]],
                        y=[iy, y],
                        mode="lines",
                        line=dict(color=color, width=width, dash="dot"),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

        for layer_idx in range(1, n_layers):
            prev_ys = layer_positions[layer_idx - 1]
            cur_ys = layer_positions[layer_idx]
            for neuron_idx, y in enumerate(cur_ys):
                grad_val = None
                neuron = hidden_layers[layer_idx][neuron_idx] if neuron_idx < len(hidden_layers[layer_idx]) else {}
                if show_grad and neuron.get("gradient") is not None:
                    g = neuron["gradient"]
                    grad_val = g.get("db", 0) if isinstance(g, dict) else g
                color, width = _edge_style(grad_val, show_grad)
                for py in prev_ys:
                    traces.append(
                        go.Scatter(
                            x=[hidden_x[layer_idx - 1], hidden_x[layer_idx]],
                            y=[py, y],
                            mode="lines",
                            line=dict(color=color, width=width, dash="dot"),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )

        for neuron_idx, y in enumerate(layer_positions[-1]):
            grad_val = None
            neuron = hidden_layers[-1][neuron_idx] if neuron_idx < len(hidden_layers[-1]) else {}
            if show_grad and neuron.get("gradient") is not None:
                g = neuron["gradient"]
                grad_val = g.get("db", 0) if isinstance(g, dict) else g
            color, width = _edge_style(grad_val, show_grad)
            traces.append(
                go.Scatter(
                    x=[hidden_x[-1], x_output],
                    y=[y, 0.5],
                    mode="lines",
                    line=dict(color=color, width=width, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        for layer_idx, neurons in enumerate(hidden_layers):
            ys = layer_positions[layer_idx]
            for neuron_idx, y in enumerate(ys):
                sel = layer_idx == selected_layer and neuron_idx == selected_neuron
                traces.append(
                    go.Scatter(
                        x=[hidden_x[layer_idx]],
                        y=[y],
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

    # Draw input nodes
    for i, iy in enumerate(input_ys):
        label = f"X{i+1}" if n_inputs > 1 else "INPUT<br>(X)"
        traces.append(
            go.Scatter(
                x=[x_input],
                y=[iy],
                mode="markers+text",
                marker=dict(size=30 if n_inputs > 1 else 36, color="#2ecc71", symbol="circle", line=dict(color="#27ae60", width=2)),
                text=[label],
                textposition="middle center",
                textfont=dict(size=8, color="white", family="Space Mono, monospace"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    traces.append(
        go.Scatter(
            x=[x_output],
            y=[0.5],
            mode="markers+text",
            marker=dict(size=32, color="#e8e8e8", line=dict(color="#aaa", width=1.5)),
            text=["Output<br>(Y)"],
            textposition="middle center",
            textfont=dict(size=8, color="#333", family="DM Sans"),
            # hoverinfo="skip",
            hovertemplate=f"<b>Output</b><br>Cliquer pour sélectionner<extra></extra>",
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
    """Répartit n neurones verticalement entre 0.1 et 0.9."""
    if n == 1:
        return [0.5]
    return [0.1 + i * (0.8 / (n - 1)) for i in range(n)]


def _edge_style(grad_val, show_grad: bool):
    """Retourne (color, width) pour une arête selon son gradient."""
    if not show_grad or grad_val is None:
        return "#888", 1.2

    if grad_val > 0:
        intensity = min(abs(grad_val), 1.0)
        b = int(180 + 75 * intensity)
        color = f"rgb(60, 100, {b})"
        width = 1.5 + 2.5 * intensity
    else:
        intensity = min(abs(grad_val), 1.0)
        r = int(220 + 35 * intensity)
        color = f"rgb({r}, 60, 60)"
        width = 1.5 + 2.5 * intensity

    return color, width
