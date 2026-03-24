"""Callbacks Dash de NeuralMythBuster."""

import json
import os
import random
from datetime import datetime

import plotly.graph_objects as go
import requests
from dash import ALL, Input, Output, State, callback_context, html

try:
    from src.interface.web_components import make_loss_badge, make_weight_row
    from src.interface.web_network import build_network_figure
except ModuleNotFoundError:
    from .web_components import make_loss_badge, make_weight_row
    from .web_network import build_network_figure


API_URL = os.getenv("NMB_API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_S = 2.5


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _get_layer_and_neuron_ids(state: dict, layer_idx: int, neuron_idx: int) -> tuple:
    """Retourne (layer_id, neuron_id) à partir des indices"""
    layers = _get_layers(state)
    if layer_idx < len(layers) and neuron_idx < len(layers[layer_idx].get("neurons", [])):
        layer_id = layers[layer_idx].get("id", layer_idx)
        neuron_id = layers[layer_idx]["neurons"][neuron_idx].get("id", neuron_idx)
        return layer_id, neuron_id
    return None, None


def _get_layers(state: dict):
    return state.get("layers") or [{"neurons": state.get("neurons", [])}]


def _normalize_selection(state: dict):
    layers = _get_layers(state)
    if not layers:
        state["selected_layer"] = 0
        state["selected_neuron"] = 0
        return [], 0, 0

    layer_idx = int(state.get("selected_layer", 0))
    layer_idx = max(0, min(layer_idx, len(layers) - 1))
    neurons = layers[layer_idx].get("neurons", [])

    if not neurons:
        neuron_idx = 0
    else:
        neuron_idx = int(state.get("selected_neuron", 0))
        neuron_idx = max(0, min(neuron_idx, len(neurons) - 1))

    state["selected_layer"] = layer_idx
    state["selected_neuron"] = neuron_idx
    return layers, layer_idx, neuron_idx


def _simulate_iteration(state: dict):
    state["loss"] = max(0.0001, state["loss"] * (0.85 + random.random() * 0.3))
    state["norm_loss"] = state["loss"]
    state["label"] = random.choice([0, 1])
    history = list(state.get("loss_history", []))
    history.append(state["norm_loss"])
    state["loss_history"] = history[-40:]

    # Démo UI: génère un gradient par neurone après chaque itération
    layers = _get_layers(state)
    for layer in layers:
        for neuron in layer.get("neurons", []):
            neuron["gradient"] = round(random.uniform(-0.35, 0.35), 4)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _backend_activation(activation: str) -> str:
    act = (activation or "sigmoid").lower()
    return act if act in {"sigmoid", "relu"} else "sigmoid"


def _build_backend_specs(state: dict) -> list[dict]:
    layers = _get_layers(state)
    specs = []
    prev_out = None

    for idx, layer in enumerate(layers):
        neurons = layer.get("neurons", [])
        n_out = max(1, len(neurons))

        if idx == 0:
            n_in = 2  # toujours 2 : features x,y des données moons
        else:
            n_in = max(1, int(prev_out or 1))

        specs.append(
            {
                "n_in": n_in,
                "n_out": n_out,
                "activation": _backend_activation(layer.get("activation", "sigmoid")),
            }
        )
        prev_out = n_out

    return specs


def _sync_backend_from_state(state: dict):
    layers = _get_layers(state)
    if not layers or not layers[0].get("neurons"):
        raise ValueError("Aucune couche/neurone à synchroniser.")

    specs = _build_backend_specs(state)
    create_res = requests.post(
        f"{API_URL}/network",
        json={"layers": specs},
        timeout=REQUEST_TIMEOUT_S,
    )
    create_res.raise_for_status()

    for layer_idx, layer in enumerate(layers):
        n_in = int(specs[layer_idx]["n_in"])
        n_out = int(specs[layer_idx]["n_out"])

        weights_matrix = [[0.0 for _ in range(n_out)] for _ in range(n_in)]
        biases = [0.0 for _ in range(n_out)]

        neurons = layer.get("neurons", [])
        for neuron_idx in range(min(n_out, len(neurons))):
            neuron = neurons[neuron_idx]
            neuron_weights = neuron.get("weights", []) or []

            for w_idx in range(n_in):
                if w_idx < len(neuron_weights):
                    weights_matrix[w_idx][neuron_idx] = _safe_float(neuron_weights[w_idx], 0.0)
            biases[neuron_idx] = _safe_float(neuron.get("bias", 0.0), 0.0)

        patch_res = requests.patch(
            f"{API_URL}/network/weights",
            json={
                "layer_index": layer_idx,
                "weights": weights_matrix,
                "biases": biases,
            },
            timeout=REQUEST_TIMEOUT_S,
        )
        patch_res.raise_for_status()


def _apply_backend_weights_snapshot(state: dict, snapshot: dict):
    layers = _get_layers(state)
    backend_layers = (snapshot or {}).get("layers", [])

    for layer_idx, layer in enumerate(layers):
        if layer_idx >= len(backend_layers):
            break

        b_layer = backend_layers[layer_idx]
        b_weights = b_layer.get("weights", []) or []
        b_biases = b_layer.get("biases", []) or []

        neurons = layer.get("neurons", [])
        for neuron_idx, neuron in enumerate(neurons):
            if neuron_idx < len(b_biases):
                neuron["bias"] = round(_safe_float(b_biases[neuron_idx], 0.0), 4)

            new_weights = []
            for row in b_weights:
                if neuron_idx < len(row):
                    new_weights.append(round(_safe_float(row[neuron_idx], 0.0), 4))
            if new_weights:
                neuron["weights"] = new_weights

            neuron["gradient"] = None


def _run_backend_iteration(state: dict) -> str:
    layers = _get_layers(state)
    if not layers or not layers[0].get("neurons"):
        return "Aucun réseau à entraîner. Ajoutez au moins une couche avec des neurones."

    try:
        _sync_backend_from_state(state)

        # input_dim est toujours 2 : les données moons ont 2 features (x, y)
        input_dim = 2
        output_dim = max(1, len(layers[-1].get("neurons", [])))

        # Utilise de vrais points moons pour l'entraînement
        import numpy as np
        X_data, y_data = _make_moons_data(n_samples=200)
        X = X_data.tolist()
        y = [[float(v)] * output_dim for v in y_data]

        train_res = requests.post(
            f"{API_URL}/network/train",
            json={"X": X, "y": y, "epochs": 1, "lr": 0.05, "loss": "bce"},
            timeout=REQUEST_TIMEOUT_S,
        )
        train_res.raise_for_status()
        train_data = train_res.json()

        final_loss = _safe_float(train_data.get("final_loss"), 0.0)
        state["loss"] = final_loss
        state["norm_loss"] = final_loss

        # Accumuler la loss dans le state (ne pas écraser avec l'historique backend)
        current_history = list(state.get("loss_history") or [])
        backend_history = list(train_data.get("loss_history", []))
        if len(backend_history) > len(current_history):
            # Le backend a un historique plus long, on l'utilise
            state["loss_history"] = backend_history[-40:]
        else:
            # On ajoute juste la nouvelle loss
            current_history.append(final_loss)
            state["loss_history"] = current_history[-40:]

        wh_res = requests.get(f"{API_URL}/network/history/weights", timeout=REQUEST_TIMEOUT_S)
        wh_res.raise_for_status()
        weight_history = wh_res.json().get("weight_history", [])
        if weight_history:
            _apply_backend_weights_snapshot(state, weight_history[-1])

        pred_res = requests.post(
            f"{API_URL}/network/predict",
            json={"X": [[1.0] * input_dim]},
            timeout=REQUEST_TIMEOUT_S,
        )
        pred_res.raise_for_status()
        preds = pred_res.json().get("predictions", [])
        if preds and preds[0]:
            state["label"] = int(_safe_float(preds[0][0], 0.0) >= 0.5)

        return "Itération backend exécutée"
    except requests.RequestException:
        return "Backend indisponible. Lancez le serveur FastAPI puis réessayez."
    except ValueError as exc:
        return str(exc)


def _make_moons_data(n_samples: int = 200, noise: float = 0.15, seed: int = 42):
    """Génère les données two-moons."""
    import numpy as np
    rng = np.random.RandomState(seed)
    n_each = n_samples // 2
    theta1 = rng.uniform(0, np.pi, n_each)
    theta2 = rng.uniform(np.pi, 2 * np.pi, n_each)
    X0 = np.column_stack([np.cos(theta1), np.sin(theta1)])
    X1 = np.column_stack([1 - np.cos(theta2), 1 - np.sin(theta2)])
    X0 += rng.normal(0, noise, X0.shape)
    X1 += rng.normal(0, noise, X1.shape)
    X = np.vstack([X0, X1])
    y = np.array([0] * n_each + [1] * n_each)
    return X, y


def _moons_figure(state: dict) -> go.Figure:
    """Graphique 2 moons avec decision boundary si le backend est disponible."""
    import numpy as np

    X, y = _make_moons_data()
    fig = go.Figure()

    # Points classe 0
    mask0 = y == 0
    fig.add_trace(go.Scatter(
        x=X[mask0, 0].tolist(), y=X[mask0, 1].tolist(),
        mode="markers",
        marker=dict(color="#3498db", size=4, opacity=0.7),
        showlegend=False,
    ))
    # Points classe 1
    mask1 = y == 1
    fig.add_trace(go.Scatter(
        x=X[mask1, 0].tolist(), y=X[mask1, 1].tolist(),
        mode="markers",
        marker=dict(color="#e74c3c", size=4, opacity=0.7),
        showlegend=False,
    ))

    # Decision boundary via l'API si disponible — grille 20x20 max pour éviter les timeouts
    try:
        xx = np.linspace(X[:, 0].min() - 0.3, X[:, 0].max() + 0.3, 20)
        yy = np.linspace(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3, 20)
        grid_x, grid_y = np.meshgrid(xx, yy)
        grid_flat = np.column_stack([grid_x.ravel(), grid_y.ravel()])  # 400 points

        pred_res = requests.post(
            f"{API_URL}/network/predict",
            json={"X": grid_flat.tolist()},
            timeout=1.0,  # timeout court pour ne pas bloquer l'UI
        )
        pred_res.raise_for_status()
        preds = pred_res.json().get("predictions", [])
        if preds:
            Z = np.array([p[0] if isinstance(p, list) else p for p in preds]).reshape(grid_x.shape)
            fig.add_trace(go.Heatmap(
                x=xx.tolist(), y=yy.tolist(), z=Z.tolist(),
                colorscale=[[0, "rgba(52,152,219,0.15)"], [1, "rgba(231,76,60,0.15)"]],
                showscale=False,
                zmin=0, zmax=1,
            ))
            fig.add_trace(go.Contour(
                x=xx.tolist(), y=yy.tolist(), z=Z.tolist(),
                showscale=False,
                contours=dict(start=0.5, end=0.5, size=0.1, coloring="none"),
                line=dict(color="#f39c12", width=2),
            ))
    except Exception:
        pass  # backend indisponible ou lent → on affiche juste les points

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,10,20,0.6)",
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False, fixedrange=True),
        yaxis=dict(visible=False, fixedrange=True, scaleanchor="x"),
        showlegend=False,
    )
    return fig


def _loss_history_figure(state: dict) -> go.Figure:
    return go.Figure(
        data=[
            go.Scatter(
                y=state.get("loss_history", []),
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
    )


def register_callbacks(app):
    @app.callback(
        Output("network-graph", "figure"),
        Input("store-state", "data"),
    )
    def update_network(state):
        """Redessine le graphe à chaque changement d'état."""
        return build_network_figure(state)

    @app.callback(
        Output("store-state", "data"),
        Output("weights-container", "children"),
        Output("neuron-title", "children"),
        Output("display-label", "children"),
        Output("display-loss", "children"),
        Output("gradient-info", "children"),
        Output("loss-history-graph", "figure"),
        Output("feedback-toast", "className"),
        Output("feedback-toast", "children"),
        Output("select-activation", "value"),
        Input("network-graph", "clickData"),
        Input("btn-play", "n_clicks"),
        Input("btn-reset", "n_clicks"),
        Input({"type": "btn-plus", "index": ALL}, "n_clicks"),
        Input({"type": "btn-minus", "index": ALL}, "n_clicks"),
        Input({"type": "weight-input", "index": ALL}, "value"),
        Input("toggle-gradient", "value"),
        Input("select-activation", "value"),
        Input("select-loss", "value"),
        Input("btn-add-neuron", "n_clicks"),
        Input("btn-remove-neuron", "n_clicks"),
        Input("btn-add-layer", "n_clicks"),
        Input("btn-remove-layer", "n_clicks"),
        State("store-state", "data"),
        prevent_initial_call=False,
    )
    def handle_interactions(
        click_data,
        play_clicks,
        reset_clicks,
        plus_clicks,
        minus_clicks,
        weight_inputs,
        gradient_toggle,
        activation,
        loss_fn,
        add_neuron_clicks,
        remove_neuron_clicks,
        add_layer_clicks,
        remove_layer_clicks,
        state,
    ):
        """Gestionnaire principal des interactions UI."""
        _ = (
            play_clicks,
            reset_clicks,
            plus_clicks,
            minus_clicks,
            weight_inputs,
        )
        ctx = callback_context
        trigger = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
        triggered_id = ctx.triggered_id

        state = dict(state)
        layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
        
        state["show_gradient"] = bool(gradient_toggle)
        state["loss_fn"] = loss_fn

        toast_message = "Prêt"
        toast_class = "feedback-toast"

        # Gestion ajout neurone
        if isinstance(triggered_id, str) and triggered_id == "btn-add-neuron" and (add_neuron_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            if selected_layer_idx < len(layers):
                current_layer = layers[selected_layer_idx]
                neurons = current_layer.get("neurons", [])
                
                # Nombre de poids = nombre de neurones de la couche précédente
                num_weights = 1
                if selected_layer_idx > 0:
                    prev_layer = layers[selected_layer_idx - 1]
                    prev_neurons = prev_layer.get("neurons", [])
                    num_weights = len(prev_neurons)
                
                # Créer nouveau neurone avec poids aléatoires
                new_neuron_id = max([n.get("id", -1) for n in neurons] + [-1]) + 1
                new_weights = [round(random.uniform(-1, 1), 4) for _ in range(num_weights)]
                new_neuron = {
                    "id": new_neuron_id,
                    "weights": new_weights,
                    "bias": round(random.uniform(-1, 1), 4),
                    "gradient": None,
                }
                neurons.append(new_neuron)
                
                # Mettre à jour les poids de la couche suivante
                if selected_layer_idx + 1 < len(layers):
                    next_layer = layers[selected_layer_idx + 1]
                    next_neurons = next_layer.get("neurons", [])
                    for next_neuron in next_neurons:
                        next_weights = next_neuron.get("weights", [])
                        next_weights.append(round(random.uniform(-1, 1), 4))
                
                state["selected_neuron"] = len(neurons) - 1
                toast_message = f"Neurone {new_neuron_id} ajouté à la couche {current_layer['id']}"
        
        # Gestion suppression neurone
        if isinstance(triggered_id, str) and triggered_id == "btn-remove-neuron" and (remove_neuron_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            if selected_layer_idx < len(layers):
                current_layer = layers[selected_layer_idx]
                neurons = current_layer.get("neurons", [])
                
                if len(neurons) > 1:  # Garder au moins 1 neurone
                    removed_neuron = neurons.pop(selected_neuron_idx)
                    
                    # Supprimer le poids correspondant dans la couche suivante
                    if selected_layer_idx + 1 < len(layers):
                        next_layer = layers[selected_layer_idx + 1]
                        next_neurons = next_layer.get("neurons", [])
                        for next_neuron in next_neurons:
                            next_weights = next_neuron.get("weights", [])
                            if selected_neuron_idx < len(next_weights):
                                next_weights.pop(selected_neuron_idx)
                    
                    # Réajuster la sélection
                    if state["selected_neuron"] >= len(neurons):
                        state["selected_neuron"] = max(0, len(neurons) - 1)
                    
                    toast_message = f"Neurone {removed_neuron.get('id')} supprimé de la couche {current_layer['id']}"
                else:
                    toast_message = "Impossible: chaque couche doit avoir au moins 1 neurone"

        # Gestion ajout couche
        if isinstance(triggered_id, str) and triggered_id == "btn-add-layer" and (add_layer_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            
            # Créer une nouvelle couche avec 2 neurones par défaut
            num_weights = len(layers[selected_layer_idx]["neurons"]) if selected_layer_idx < len(layers) else 1
            new_layer_id = max([l.get("id", -1) for l in layers] + [-1]) + 1
            new_neurons = []
            for n in range(2):
                new_neuron_id = max([neuron.get("id", -1) for layer in layers for neuron in layer.get("neurons", [])] + [-1]) + 1
                new_neuron = {
                    "id": new_neuron_id,
                    "weights": [round(random.uniform(-1, 1), 4) for _ in range(num_weights)],
                    "bias": round(random.uniform(-1, 1), 4),
                    "gradient": None,
                }
                new_neurons.append(new_neuron)
            
            new_layer = {
                "id": new_layer_id,
                "activation": "sigmoid",
                "neurons": new_neurons,
            }
            layers.append(new_layer)
            
            state["selected_layer"] = len(layers) - 1
            state["selected_neuron"] = 0
            toast_message = f"Couche {new_layer_id} ajoutée avec 2 neurones"
        
        # Gestion suppression couche
        if isinstance(triggered_id, str) and triggered_id == "btn-remove-layer" and (remove_layer_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            
            if len(layers) > 1:  # Garder au moins 1 couche
                removed_layer = layers.pop(selected_layer_idx)
                
                # Réajuster la sélection
                if state["selected_layer"] >= len(layers):
                    state["selected_layer"] = max(0, len(layers) - 1)
                
                toast_message = f"Couche {removed_layer.get('id')} supprimée"
            else:
                toast_message = "Impossible: il doit rester au moins 1 couche"

        if isinstance(triggered_id, str) and triggered_id == "btn-reset":
            state["loss"] = None
            state["norm_loss"] = None
            state["label"] = None
            state["loss_history"] = []
            toast_message = "État réinitialisé"

        if isinstance(triggered_id, str) and triggered_id == "btn-play":
            toast_message = _run_backend_iteration(state)

        if "network-graph.clickData" in trigger and click_data:
            pts = click_data.get("points", [])
            if pts and pts[0].get("customdata") is not None:
                cd = pts[0]["customdata"]
                if isinstance(cd, dict) and "layer" in cd and "neuron" in cd:
                    try:
                        layer_idx = int(cd.get("layer", 0))
                        neuron_idx = int(cd.get("neuron", 0))
                        state["selected_layer"] = layer_idx
                        state["selected_neuron"] = neuron_idx
                        layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
                        toast_message = f"Couche {selected_layer_idx + 1} · Neurone {selected_neuron_idx + 1} sélectionné"
                    except (TypeError, ValueError):
                        pass
                elif isinstance(cd, int):
                    state["selected_layer"] = 0
                    state["selected_neuron"] = cd
                    layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
                    toast_message = f"Couche {selected_layer_idx + 1} · Neurone {selected_neuron_idx + 1} sélectionné"

        if trigger.startswith("{"):
            try:
                trigger_prop = trigger.split(".")[-1]
                trigger_id = json.loads(trigger.split(".")[0])
                btn_type = trigger_id.get("type")
                weight_idx = int(trigger_id.get("index", -1))

                layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
                selected_neuron = layers[selected_layer_idx]["neurons"][selected_neuron_idx]
                neuron_weights = selected_neuron.get("weights", [])

                if 0 <= weight_idx < len(neuron_weights):
                    if btn_type == "btn-plus" and trigger_prop == "n_clicks":
                        neuron_weights[weight_idx] = round(neuron_weights[weight_idx] + 0.01, 4)
                        toast_message = f"w{weight_idx} augmenté"
                    elif btn_type == "btn-minus" and trigger_prop == "n_clicks":
                        neuron_weights[weight_idx] = round(neuron_weights[weight_idx] - 0.01, 4)
                        toast_message = f"w{weight_idx} diminué"
                    elif btn_type == "weight-input" and trigger_prop == "value":
                        raw_value = None
                        if isinstance(weight_inputs, list) and weight_idx < len(weight_inputs):
                            raw_value = weight_inputs[weight_idx]
                        if raw_value is not None:
                            try:
                                neuron_weights[weight_idx] = round(float(raw_value), 4)
                                toast_message = f"w{weight_idx} édité"
                            except (ValueError, TypeError):
                                pass
            except (TypeError, ValueError, json.JSONDecodeError):
                pass

        # Gestion activation par couche
        layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
        if selected_layer_idx < len(layers):
            current_layer = layers[selected_layer_idx]
            current_layer["activation"] = activation
            state["activation_value"] = activation
        else:
            activation = state.get("activation_value", "sigmoid")

        layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
        
        if selected_layer_idx >= len(layers) or not layers[selected_layer_idx].get("neurons"):
            # État de secours si pas de couche/neurone
            weight_rows = []
            neuron_title = "Aucun neurone"
            gradient = None
        else:
            neuron = layers[selected_layer_idx]["neurons"][selected_neuron_idx]
            weights = neuron.get("weights", [])
            gradient = neuron.get("gradient")
            
            weight_rows = [make_weight_row(i, w, gradient, bool(gradient_toggle)) for i, w in enumerate(weights)]
            neuron_title = f"L{selected_layer_idx + 1} · N{selected_neuron_idx + 1}"
        
        loss_badge = make_loss_badge(state.get("norm_loss"))

        show_grad = bool(gradient_toggle)
        if show_grad and gradient is not None:
            direction = "tourner +" if gradient > 0 else "tourner −"
            grad_html = html.Div(
                [
                    html.Span(f"∇ = {gradient:.4f}", style={"color": "#3498db" if gradient > 0 else "#e74c3c"}),
                    html.Br(),
                    html.Span(direction, style={"color": "#888"}),
                ]
            )
        elif show_grad:
            # Gradient enabled mais pas encore calculé
            grad_html = html.Span("Lancez une itération\npour voir le gradient.", style={"color": "#888", "fontSize": "11px"})
        else:
            grad_html = html.Span("Cochez le gradient\npour voir les indications.", style={"color": "#555", "fontSize": "11px"})

        state["last_update"] = _now_hms()
        state["notification"] = toast_message

        loss_history_fig = _loss_history_figure(state)

        return (
            state,
            weight_rows,
            neuron_title,
            str(state.get("label", "?")),
            loss_badge,
            grad_html,
            loss_history_fig,
            toast_class,
            state.get("notification", "Prêt"),
            activation,
        )

    @app.callback(
        Output("moons-graph", "figure"),
        Input("store-state", "data"),
        prevent_initial_call=False,
    )
    def update_moons(state):
        """Callback indépendant pour le graphique 2 moons — ne bloque pas l'UI principale."""
        return _moons_figure(state or {})
