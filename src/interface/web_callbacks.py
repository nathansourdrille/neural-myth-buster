"""
Callbacks Dash de NeuralMythBuster.

Ce module contient toute la logique interactive de l'interface web.
Il gère :
- La communication avec le backend FastAPI (synchronisation, prédictions, modifications).
- Les interactions utilisateur (clics sur le graphe, boutons, sliders).
- La mise à jour de l'état (state) de l'application et des composants visuels.
"""

import json
import os
from datetime import datetime

import plotly.graph_objects as go
import requests
from dash import ALL, Input, Output, State, callback_context, html, no_update

try:
    from src.interface.web_components import make_loss_badge, make_weight_row
    from src.interface.web_network import build_network_figure
except ModuleNotFoundError:
    from .web_components import make_loss_badge, make_weight_row
    from .web_network import build_network_figure


API_URL = os.getenv("NMB_API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_S = 2.5


def _push_single_weight(state: dict, layer_idx: int, neuron_idx: int, weight_idx: int, value: float):
    """
    Envoie une modification ponctuelle d'un poids au backend.

    Args:
        state (dict): L'état actuel de l'application.
        layer_idx (int): Index de la couche concernée.
        neuron_idx (int): Index du neurone concerné.
        weight_idx (int): Index du poids concerné.
        value (float): La nouvelle valeur du poids.
    """
    try:
        requests.patch(
            f"{API_URL}/network/weights/single",
            json={
                "layer_index": layer_idx,
                "neuron_index": neuron_idx,
                "weight_index": weight_idx,
                "value": value,
            },
            timeout=REQUEST_TIMEOUT_S,
        )
    except requests.RequestException:
        pass  # Le backend n'est peut-être pas démarré


def _backend_add_neuron(layer_idx: int):
    """
    Demande au backend d'ajouter un neurone à une couche spécifique.

    Args:
        layer_idx (int): Index de la couche à laquelle ajouter un neurone.

    Returns:
        dict | None: Le dictionnaire représentant le réseau mis à jour, ou None en cas d'erreur.
    """
    try:
        r = requests.post(
            f"{API_URL}/network/neuron/add",
            json={"layer_index": layer_idx},
            timeout=REQUEST_TIMEOUT_S,
        )
        r.raise_for_status()
        return r.json().get("network")
    except requests.RequestException:
        return None


def _backend_remove_neuron(layer_idx: int, neuron_idx: int):
    """
    Demande au backend de supprimer un neurone spécifique.

    Args:
        layer_idx (int): Index de la couche concernée.
        neuron_idx (int): Index du neurone à supprimer.

    Returns:
        dict | None: Le dictionnaire représentant le réseau mis à jour, ou None en cas d'erreur.
    """
    try:
        r = requests.post(
            f"{API_URL}/network/neuron/remove",
            json={"layer_index": layer_idx, "neuron_index": neuron_idx},
            timeout=REQUEST_TIMEOUT_S,
        )
        r.raise_for_status()
        return r.json().get("network")
    except requests.RequestException:
        return None


def _backend_add_layer(after_layer_idx: int, n_neurons: int = 2, activation: str = "sigmoid"):
    """
    Demande au backend d'insérer une nouvelle couche après une couche donnée.

    Args:
        after_layer_idx (int): Index après lequel insérer la couche.
        n_neurons (int): Nombre de neurones dans la nouvelle couche.
        activation (str): Fonction d'activation de la nouvelle couche.

    Returns:
        dict | None: Le dictionnaire représentant le réseau mis à jour, ou None en cas d'erreur.
    """
    try:
        r = requests.post(
            f"{API_URL}/network/layer/add",
            json={
                "after_layer_index": after_layer_idx,
                "n_neurons": n_neurons,
                "activation": activation,
            },
            timeout=REQUEST_TIMEOUT_S,
        )
        r.raise_for_status()
        return r.json().get("network")
    except requests.RequestException:
        return None


def _backend_remove_layer(layer_idx: int):
    """
    Demande au backend de supprimer une couche spécifique.

    Args:
        layer_idx (int): Index de la couche à supprimer.

    Returns:
        dict | None: Le dictionnaire représentant le réseau mis à jour, ou None en cas d'erreur.
    """
    try:
        r = requests.post(
            f"{API_URL}/network/layer/remove",
            json={"layer_index": layer_idx},
            timeout=REQUEST_TIMEOUT_S,
        )
        r.raise_for_status()
        return r.json().get("network")
    except requests.RequestException:
        return None


def _backend_update_activation(layer_idx: int, activation: str):
    """
    Envoie une modification de la fonction d'activation d'une couche au backend.

    Args:
        layer_idx (int): Index de la couche concernée.
        activation (str): Le nom de la nouvelle fonction d'activation.
    """
    try:
        requests.patch(
            f"{API_URL}/network/activation",
            json={"layer_index": layer_idx, "activation": activation},
            timeout=REQUEST_TIMEOUT_S,
        )
    except requests.RequestException:
        pass


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


# def _get_layer_and_neuron_ids(state: dict, layer_idx: int, neuron_idx: int) -> tuple:
#     """Retourne (layer_id, neuron_id) à partir des indices"""
#     layers = _get_layers(state)
#     if layer_idx < len(layers) and neuron_idx < len(layers[layer_idx].get("neurons", [])):
#         layer_id = layers[layer_idx].get("id", layer_idx)
#         neuron_id = layers[layer_idx]["neurons"][neuron_idx].get("id", neuron_idx)
#         return layer_id, neuron_id
#     return None, None


def _get_layers(state: dict):
    return state.get("layers") or [{"neurons": state.get("neurons", [])}]


def _normalize_selection(state: dict):
    """
    Normalise la sélection de la couche et du neurone dans l'état.
    S'assure que les indices sélectionnés sont valides par rapport à l'architecture actuelle.

    Args:
        state (dict): L'état de l'application.

    Returns:
        tuple: (liste_couches, index_couche_normalisé, index_neurone_normalisé)
    """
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


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _backend_activation(activation: str) -> str:
    act = (activation or "sigmoid").lower()
    return act if act in {"sigmoid", "relu", "tanh"} else "sigmoid"


def _build_backend_specs(state: dict, input_dim: int | None = None) -> list[dict]:
    """
    Construit les spécifications de l'architecture du réseau pour le backend.

    Args:
        state (dict): L'état de l'application.
        input_dim (int, optional): Dimension d'entrée (X). Defaults to None.

    Returns:
        list[dict]: Liste de dictionnaires définissant n_in, n_out et l'activation pour chaque couche.
    """
    layers = _get_layers(state)
    specs = []
    prev_out = None

    for idx, layer in enumerate(layers):
        neurons = layer.get("neurons", [])
        n_out = max(1, len(neurons))

        if idx == 0:
            if input_dim is not None:
                n_in = input_dim
            else:
                first_weights = []
                if neurons:
                    first_weights = neurons[0].get("weights", []) or []
                n_in = max(1, len(first_weights))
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


def _sync_backend_from_state(state: dict, input_dim: int | None = None):
    """
    Synchronise l'entièreté du réseau backend avec l'état actuel du frontend.
    Utile lors de l'initialisation ou de changements structurels majeurs.

    Args:
        state (dict): L'état de l'application.
        input_dim (int, optional): Dimension d'entrée forcée. Defaults to None.
    """
    layers = _get_layers(state)
    if not layers or not layers[0].get("neurons"):
        raise ValueError("Aucune couche/neurone à synchroniser.")

    specs = _build_backend_specs(state, input_dim=input_dim)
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


def _apply_backend_network(state: dict, network: dict):
    """
    Applique les données d'un réseau complet (poids, biais, gradients) à l'état frontend.

    Args:
        state (dict): L'état de l'application à mettre à jour.
        network (dict): Le dictionnaire réseau provenant du backend.
    """
    backend_layers = network.get("layers", [])
    layers = _get_layers(state)

    for layer_idx, layer in enumerate(layers):
        if layer_idx >= len(backend_layers):
            break
        b_layer = backend_layers[layer_idx]
        b_neurons = b_layer.get("neurons", [])
        neurons = layer.get("neurons", [])

        for neuron_idx, neuron in enumerate(neurons):
            if neuron_idx >= len(b_neurons):
                break
            bn = b_neurons[neuron_idx]
            neuron["weights"] = [round(_safe_float(w, 0.0), 4) for w in bn.get("weights", [])]
            neuron["bias"] = round(_safe_float(bn.get("biase", 0.0), 0.0), 4)
            neuron["gradient"] = bn.get("gradient")  # dict {"dW": [...], "db": float} or None


def _rebuild_state_from_backend(state: dict, network: dict):
    """Fully replace state layers from a backend network dict (to_dict()).

    Unlike _apply_backend_network, this handles layer/neuron count changes
    so the frontend always mirrors the backend after structural operations."""
    backend_layers = network.get("layers", [])
    new_layers = []
    for layer_idx, b_layer in enumerate(backend_layers):
        b_neurons = b_layer.get("neurons", [])
        neurons = []
        for neuron_idx, bn in enumerate(b_neurons):
            neurons.append({
                "id": neuron_idx,
                "weights": [round(_safe_float(w, 0.0), 4) for w in bn.get("weights", [])],
                "bias": round(_safe_float(bn.get("biase", 0.0), 0.0), 4),
                "gradient": bn.get("gradient"),
            })
        act = b_layer.get("activation", "sigmoid")
        if isinstance(act, str):
            act = act.lower()
        new_layers.append({
            "id": layer_idx,
            "activation": act,
            "neurons": neurons,
        })
    state["layers"] = new_layers


def _ensure_dataset_exists() -> str | None:
    """Make sure a moons dataset is available. Returns error message or None."""
    try:
        ds_check = requests.get(f"{API_URL}/dataset", timeout=REQUEST_TIMEOUT_S)
        if ds_check.status_code == 404:
            requests.post(
                f"{API_URL}/dataset",
                json={"n_samples": 200, "noise": 0.2},
                timeout=REQUEST_TIMEOUT_S,
            ).raise_for_status()
    except requests.RequestException:
        return "Backend unavailable. Start the FastAPI server and try again."
    return None


def _advance_to_next_point(state: dict) -> str:
    """
    Récupère le point de données suivant du dataset (mélangé) et le stocke dans l'état.
    Réinitialise également les gradients affichés.

    Args:
        state (dict): L'état de l'application.

    Returns:
        str: Message de statut.
    """
    err = _ensure_dataset_exists()
    if err:
        return err

    try:
        sample_res = requests.get(f"{API_URL}/dataset/sample", timeout=REQUEST_TIMEOUT_S)
        sample_res.raise_for_status()
        sample = sample_res.json()

        state["current_X"] = sample["X"]       # list[float], e.g. [x1, x2]
        state["current_y"] = sample["y"]       # list[float], e.g. [0.0] or [1.0]
        state["label"] = int(_safe_float(sample["y"][0], 0.0))

        # Réinitialisation des gradients sur chaque neurone pour un nouvel affichage
        for layer in _get_layers(state):
            for neuron in layer.get("neurons", []):
                neuron["gradient"] = None

        epoch = sample.get("epoch", "?")
        remaining = sample.get("remaining", "?")
        return f"Next point loaded (epoch {epoch}, {remaining} remaining)"
    except requests.RequestException:
        return "Backend unavailable. Start the FastAPI server and try again."


def _run_forward_pass(state: dict) -> str:
    """
    Exécute une passe avant (forward pass) sur le point de données actuel.
    Calcule la perte et les gradients, mais ne met PAS à jour les poids.

    Args:
        state (dict): L'état de l'application.

    Returns:
        str: Message de statut.
    """
    layers = _get_layers(state)
    if not layers or not layers[0].get("neurons"):
        return "No network found. Please add at least one layer with neurons."

    try:
        # Récupération automatique du premier échantillon si aucun n'est chargé
        if state.get("current_X") is None:
            msg = _advance_to_next_point(state)
            if "indisponible" in msg:
                return msg

        X = [state["current_X"]]   # forme (1, 2)
        y = [state["current_y"]]   # forme (1, 1)
        input_dim = len(state["current_X"])

        # Synchronisation frontend -> backend si nécessaire
        try:
            net_check = requests.get(f"{API_URL}/network/weights", timeout=REQUEST_TIMEOUT_S)
            backend_exists = net_check.status_code == 200
        except requests.RequestException:
            backend_exists = False
        if not backend_exists:
            _sync_backend_from_state(state, input_dim=input_dim)

        # Traduction du nom de la fonction de perte
        loss_name = state.get("loss_fn", "BinaryCrossEntropy").lower()
        if "cross" in loss_name or "bce" in loss_name:
            backend_loss = "bce"
        else:
            backend_loss = "mse"

        # Exécution de la prédiction (forward + calcul des gradients sans mise à jour)
        pred_res = requests.post(
            f"{API_URL}/network/predict",
            json={"X": X, "y": y, "loss": backend_loss},
            timeout=REQUEST_TIMEOUT_S,
        )
        pred_res.raise_for_status()
        pred_data = pred_res.json()

        # Loss and history update
        final_loss = _safe_float(pred_data.get("loss"), 0.0)
        state["loss"] = final_loss
        state["norm_loss"] = final_loss
        history = list(state.get("loss_history", []))
        history.append(final_loss)
        state["loss_history"] = history

        # Apply received gradients to visual state
        network = pred_data.get("network", {})
        if network:
            _apply_backend_network(state, network)

        # Predicted label determination
        preds = pred_data.get("predictions", [])
        if preds and preds[0]:
            state["predicted_label"] = int(_safe_float(preds[0][0], 0.0) >= 0.5)

        # Fetch global validation loss
        val_res = requests.get(f"{API_URL}/dataset/validation_loss?loss={backend_loss}", timeout=REQUEST_TIMEOUT_S)
        if val_res.ok:
            val_loss = _safe_float(val_res.json().get("val_loss"), None)
            if val_loss is not None:
                state["val_loss"] = val_loss
                val_history = list(state.get("val_loss_history", []))
                val_history.append(val_loss)
                state["val_loss_history"] = val_history

        return "Forward pass complete — adjust the weights and rerun the forward pass"
    except requests.RequestException:
        return "Backend unavailable. Start the FastAPI server and try again"
    except ValueError as exc:
        return str(exc)


def _moons_figure(state: dict, is_modal: bool = False) -> go.Figure:
    """Graphique 2-moons avec points du dataset backend + frontière de décision si possible."""
    import numpy as np

    fig = go.Figure()

    # 1) Récupère le dataset depuis le backend (et le crée au besoin)
    try:
        ds_res = requests.get(f"{API_URL}/dataset", timeout=REQUEST_TIMEOUT_S)
        if ds_res.status_code == 404:
            requests.post(
                f"{API_URL}/dataset",
                json={"n_samples": 200, "noise": 0.2},
                timeout=REQUEST_TIMEOUT_S,
            ).raise_for_status()
            ds_res = requests.get(f"{API_URL}/dataset", timeout=REQUEST_TIMEOUT_S)
        ds_res.raise_for_status()

        ds_data = ds_res.json()
        X = np.array(ds_data.get("X", []) or [], dtype=float)
        y = np.array(ds_data.get("y", []) or [], dtype=float)

        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] < 2:
            raise ValueError("Invalid dataset")

        if y.ndim == 2 and y.shape[1] >= 1:
            y = y[:, 0]
        elif y.ndim == 1:
            pass
        else:
            y = np.zeros((X.shape[0],), dtype=float)

    except Exception:
        # Backend unavailable or dataset not usable → empty but stable figure
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(10,10,20,0.6)",
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(visible=False, fixedrange=True),
            yaxis=dict(visible=False, fixedrange=True),
            showlegend=False,
        )
        return fig

    # 2) Frontière de décision via /network/predict (optionnelle)
    try:
        x_pad = 0.3
        y_pad = 0.3
        xx = np.linspace(float(X[:, 0].min()) - x_pad, float(X[:, 0].max()) + x_pad, 50)
        yy = np.linspace(float(X[:, 1].min()) - y_pad, float(X[:, 1].max()) + y_pad, 50)
        grid_x, grid_y = np.meshgrid(xx, yy)
        grid_flat = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        pred_res = requests.post(
            f"{API_URL}/network/predict",
            json={"X": grid_flat.tolist()},
            timeout=REQUEST_TIMEOUT_S,
        )
        pred_res.raise_for_status()
        preds = pred_res.json().get("predictions", []) or []

        if preds:
            vals = [p[0] if isinstance(p, list) and p else p for p in preds]
            Z = np.array(vals, dtype=float).reshape(grid_x.shape)

            fig.add_trace(
                go.Heatmap(
                    x=xx.tolist(),
                    y=yy.tolist(),
                    z=Z.tolist(),
                    colorscale=[[0, "rgba(52,152,219,0.7)"], [1, "rgba(231,76,60,0.7)"]],
                    showscale=False,
                    hoverinfo="skip",
                )
            )
            z_mid = float((Z.min() + Z.max()) / 2)
            fig.add_trace(
                go.Contour(
                    x=xx.tolist(),
                    y=yy.tolist(),
                    z=Z.tolist(),
                    showscale=False,
                    contours=dict(start=z_mid, end=z_mid, size=0.01, coloring="none"),
                    line=dict(color="#f39c12", width=2),
                    hoverinfo="skip",
                )
            )
    except Exception:
        pass

    # 3) Points du dataset (toujours affichés si dataset récupéré)
    mask0 = y < 0.5
    mask1 = ~mask0

    fig.add_trace(
        go.Scatter(
            x=X[mask0, 0].tolist(),
            y=X[mask0, 1].tolist(),
            mode="markers",
            marker=dict(color="#3498db", size=6 if is_modal else 4, opacity=0.78),
            showlegend=False,
            hoverinfo="skip" if not is_modal else "x+y",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=X[mask1, 0].tolist(),
            y=X[mask1, 1].tolist(),
            mode="markers",
            marker=dict(color="#e74c3c", size=6 if is_modal else 4, opacity=0.78),
            showlegend=False,
            hoverinfo="skip" if not is_modal else "x+y",
        )
    )

    current_x = state.get("current_X")
    if current_x is not None and len(current_x) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[current_x[0]],
                y=[current_x[1]],
                mode="markers",
                marker=dict(
                    color="#f1c40f",
                    size=10 if is_modal else 8,
                    line=dict(color="#ffffff", width=1.5)
                ),
                showlegend=False,
                hoverinfo="skip" if not is_modal else "x+y",
            )
        )

    if is_modal:
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(10,10,20,0.9)",
            margin=dict(l=40, r=40, t=40, b=40),
            xaxis=dict(visible=True, fixedrange=False, gridcolor="#252545", zeroline=False, tickfont=dict(color="#888")),
            yaxis=dict(visible=True, fixedrange=False, gridcolor="#252545", zeroline=False, tickfont=dict(color="#888"), scaleanchor="x"),
            showlegend=False,
        )
    else:
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(10,10,20,0.6)",
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(visible=False, fixedrange=True),
            yaxis=dict(visible=False, fixedrange=True),
            showlegend=False,
        )
    return fig



def _loss_history_figure(state: dict, full_history: bool = False) -> go.Figure:
    """Génère le graphique de l'historique de la perte (Loss)."""
    fig = go.Figure()
    
    y_train = state.get("loss_history", [])
    y_val = state.get("val_loss_history", [])
    
    if not full_history:
        y_train = y_train[-40:]
        y_val = y_val[-40:]

    fig.add_trace(go.Scatter(
        y=y_train,
        name="Train Loss",
        mode="lines",
        line=dict(color="#3498db", width=2 if full_history else 1.5),
        fill="tozeroy" if not full_history else None,
        fillcolor="rgba(52,152,219,0.08)",
        hoverinfo="skip",
    ))
    
    if y_val:
        fig.add_trace(go.Scatter(
            y=y_val,
            name="Val Loss",
            mode="lines",
            line=dict(color="#2ecc71", width=2 if full_history else 1.5),
            hoverinfo="skip",
        ))

    layout_args = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=4, r=4, t=4, b=4),
        xaxis=dict(visible=False, fixedrange=True),
        yaxis=dict(visible=False, fixedrange=True),
        showlegend=False,
        uirevision=True, # Préserve le zoom lors des mises à jour
    )
    
    if full_history:
        layout_args.update(
            margin=dict(l=50, r=20, t=40, b=50),
            xaxis=dict(visible=True, fixedrange=False, title="Iterations", gridcolor="#222", tickfont=dict(color="#888")),
            yaxis=dict(visible=True, fixedrange=False, title="Loss", gridcolor="#222", tickfont=dict(color="#888")),
            showlegend=True,
            legend=dict(font=dict(color="#ccc"), bgcolor="rgba(0,0,0,0)"),
            plot_bgcolor="rgba(10,10,20,0.4)",
        )
        
    fig.update_layout(**layout_args)
    return fig


def _build_moons_from_snapshot(snapshot: dict) -> go.Figure:
    """Builds a 2-moons decision boundary figure from a weight-history snapshot."""
    import numpy as np

    fig = go.Figure()
    grid = snapshot.get("grid") if snapshot else None

    if grid:
        xx = np.array(grid["xx"], dtype=float)
        yy = np.array(grid["yy"], dtype=float)
        Z = np.array(grid["Z"], dtype=float)
        X = np.array(grid.get("X", []), dtype=float)
        y = np.array(grid.get("y", []), dtype=float)

        fig.add_trace(go.Heatmap(
            x=xx.tolist(), y=yy.tolist(), z=Z.tolist(),
            colorscale=[[0, "rgba(52,152,219,0.7)"], [1, "rgba(231,76,60,0.7)"]],
            showscale=False, hoverinfo="skip",
        ))
        z_mid = float((Z.min() + Z.max()) / 2)
        fig.add_trace(go.Contour(
            x=xx.tolist(), y=yy.tolist(), z=Z.tolist(),
            showscale=False,
            contours=dict(start=z_mid, end=z_mid, size=0.01, coloring="none"),
            line=dict(color="#f39c12", width=2),
            hoverinfo="skip",
        ))

        if X.ndim == 2 and X.shape[0] > 0:
            mask0 = y < 0.5
            mask1 = ~mask0
            fig.add_trace(go.Scatter(
                x=X[mask0, 0].tolist(), y=X[mask0, 1].tolist(),
                mode="markers", marker=dict(color="#3498db", size=4, opacity=0.8),
                showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=X[mask1, 0].tolist(), y=X[mask1, 1].tolist(),
                mode="markers", marker=dict(color="#e74c3c", size=4, opacity=0.8),
                showlegend=False, hoverinfo="skip",
            ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,10,20,0.6)",
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False, fixedrange=True),
        yaxis=dict(visible=False, fixedrange=True, scaleanchor="x"),
        showlegend=False,
    )
    return fig




def _build_weight_figure(history: list, step_idx: int):
    """Construit les heatmaps des matrices W pour une étape de l'historique."""
    import numpy as np
    from plotly.subplots import make_subplots

    n = len(history)
    step_idx = max(0, min(step_idx, n - 1))
    layers_data = history[step_idx].get("layers", [])
    n_layers = len(layers_data)
    if n_layers == 0:
        return go.Figure(), "Aucune donnée."

    fig = make_subplots(
        rows=1, cols=n_layers,
        subplot_titles=[f"Couche {i + 1}" for i in range(n_layers)],
        horizontal_spacing=0.08,
    )
    for col_idx, layer in enumerate(layers_data):
        W = layer.get("weights", [])
        if not W:
            continue
        W_arr = np.array(W, dtype=float)
        if W_arr.ndim == 1:
            W_arr = W_arr.reshape(-1, 1)
        n_in, n_out = W_arr.shape
        annotations = [[f"{W_arr[r, c]:.2f}" for c in range(n_out)] for r in range(n_in)]
        fig.add_trace(
            go.Heatmap(
                z=W_arr.tolist(),
                x=[f"n{j+1}" for j in range(n_out)],
                y=[f"x{i+1}" for i in range(n_in)],
                colorscale=[[0.0, "rgb(214,39,40)"], [0.5, "rgb(30,30,50)"], [1.0, "rgb(31,119,180)"]],
                zmid=0,
                showscale=col_idx == n_layers - 1,
                colorbar=dict(thickness=10, len=0.8, title=dict(text="w", font=dict(size=10, color="#888")), tickfont=dict(size=9, color="#888")),
                text=annotations,
                texttemplate="%{text}",
                textfont=dict(size=11, color="#e0e0e0", family="Space Mono"),
                hovertemplate="<b>%{y} → %{x}</b><br>w = %{z:.4f}<extra></extra>",
            ),
            row=1, col=col_idx + 1,
        )

    max_rows = max((len(l.get("weights", [])) for l in layers_data), default=1)
    fig.update_layout(
        height=max(220, max_rows * 54 + 80),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,30,0.9)",
        margin=dict(l=20, r=40, t=40, b=20),
        font=dict(color="#c8c8e8", family="DM Sans"),
    )
    for i in range(1, n_layers + 1):
        fig.update_xaxes(tickfont=dict(size=10, color="#aaa", family="Space Mono"), row=1, col=i)
        fig.update_yaxes(tickfont=dict(size=10, color="#aaa", family="Space Mono"), row=1, col=i)

    loss_val = history[step_idx].get("loss")
    val_loss_val = history[step_idx].get("val_loss")
    loss_str = f"   ·   loss = {loss_val:.4f}" if loss_val is not None else ""
    val_loss_str = f"   ·   val_loss = {val_loss_val:.4f}" if val_loss_val is not None else ""
    return fig, f"Iteration {step_idx + 1} / {n}   ·   {n_layers} layer(s){loss_str}{val_loss_str}"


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
        Output("display-val-loss", "children"),
        Output("gradient-info", "children"),
        Output("loss-history-graph", "figure"),
        Output("feedback-toast", "className"),
        Output("feedback-toast", "children"),
        Output("select-activation", "value"),
        Output("moons-graph", "figure"),
        Input("network-graph", "clickData"),
        Input("btn-play", "n_clicks"),
        Input("btn-next-point", "n_clicks"),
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
        Input("btn-gen-dataset", "n_clicks"),
        State("store-state", "data"),
        State("select-dataset", "value"),
        prevent_initial_call=False,
    )
    def handle_interactions(
        click_data,
        play_clicks,
        next_point_clicks,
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
        gen_dataset_clicks,
        state,
        dataset_type,
    ):
        """
        Gestionnaire d'événements central (Big Callback).
        
        Cette fonction réagit à presque toutes les interactions utilisateur :
        - Clic sur un neurone du graphe (sélection).
        - Modification des poids (via boutons +/- ou saisie directe).
        - Changement des paramètres (activation, loss).
        - Modification de la structure du réseau (ajout/suppression de neurones/couches).
        - Commandes d'exécution (Play/Forward, Next Point, Reset).
        - Génération de dataset.

        Elle met à jour l'état (state) global et tous les composants visuels dépendants.
        """
        _ = (
            play_clicks,
            next_point_clicks,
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

        toast_message = "Ready"
        toast_class = "feedback-toast"

        # Gestion génération dataset
        if isinstance(triggered_id, str) and triggered_id == "btn-gen-dataset" and (gen_dataset_clicks or 0) > 0:
            # Reset état + poids aléatoires avant de générer
            state["loss"] = None
            state["norm_loss"] = None
            state["val_loss"] = None
            state["label"] = None
            state["current_X"] = None
            state["current_y"] = None
            state["loss_history"] = []
            state["val_loss_history"] = []
            try:
                specs = _build_backend_specs(state, input_dim=2)
                res = requests.post(f"{API_URL}/network", json={"layers": specs}, timeout=REQUEST_TIMEOUT_S)
                if res.ok:
                    _rebuild_state_from_backend(state, res.json().get("network", {}))
            except requests.RequestException:
                pass

            ds_type = dataset_type or "moons"
            try:
                ds_res = requests.post(
                    f"{API_URL}/dataset",
                    json={"dataset_type": ds_type, "n_samples": 200, "noise": 0.2},
                    timeout=REQUEST_TIMEOUT_S,
                )
                ds_res.raise_for_status()
                n = ds_res.json().get("n_samples", 0)
                _advance_to_next_point(state)
                toast_message = f"Dataset {ds_type} generated ({n} points)"
            except requests.RequestException:
                toast_message = "Backend unavailable. Start the FastAPI server."

        # Gestion ajout neurone
        if isinstance(triggered_id, str) and triggered_id == "btn-add-neuron" and (add_neuron_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            if selected_layer_idx == len(layers) - 1:
                toast_message = "Error: Output layer must have exactly one neuron"
            elif selected_layer_idx < len(layers):
                network = _backend_add_neuron(selected_layer_idx)
                if network:
                    _rebuild_state_from_backend(state, network)
                    layers = _get_layers(state)
                state["selected_neuron"] = max(0, len(layers[selected_layer_idx].get("neurons", [])) - 1) if selected_layer_idx < len(layers) else 0
                toast_message = f"Neuron added to Layer {selected_layer_idx + 1}"

        # Gestion suppression neurone
        if isinstance(triggered_id, str) and triggered_id == "btn-remove-neuron" and (remove_neuron_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            if selected_layer_idx == len(layers) - 1:
                toast_message = "Error: Output layer must have exactly one neuron"
            elif selected_layer_idx < len(layers):
                neurons = layers[selected_layer_idx].get("neurons", [])
                if len(neurons) > 1:
                    network = _backend_remove_neuron(selected_layer_idx, selected_neuron_idx)
                    if network:
                        _rebuild_state_from_backend(state, network)
                        layers = _get_layers(state)
                    if state["selected_neuron"] >= len(layers[selected_layer_idx].get("neurons", [])):
                        state["selected_neuron"] = max(0, len(layers[selected_layer_idx].get("neurons", [])) - 1)
                    toast_message = f"Neuron removed from Layer {selected_layer_idx + 1}"
                else:
                    toast_message = "Error: Each layer must have at least 1 neuron"

        # Gestion ajout couche (insère avant la couche de sortie, jamais après)
        if isinstance(triggered_id, str) and triggered_id == "btn-add-layer" and (add_layer_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            # Always insert before the output (last) layer
            insert_idx = min(selected_layer_idx, len(layers) - 2)
            network = _backend_add_layer(insert_idx, n_neurons=2, activation="sigmoid")
            if network:
                _rebuild_state_from_backend(state, network)
                layers = _get_layers(state)
            state["selected_layer"] = min(insert_idx + 1, len(layers) - 2)
            state["selected_neuron"] = 0
            toast_message = f"Layer added at position {insert_idx + 1}"

        # Gestion suppression couche (cannot remove the output layer)
        if isinstance(triggered_id, str) and triggered_id == "btn-remove-layer" and (remove_layer_clicks or 0) > 0:
            layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
            if selected_layer_idx == len(layers) - 1:
                toast_message = "Error: Output layer cannot be removed"
            elif len(layers) > 2:  # keep at least 1 hidden + output
                network = _backend_remove_layer(selected_layer_idx)
                if network:
                    _rebuild_state_from_backend(state, network)
                    layers = _get_layers(state)
                if state["selected_layer"] >= len(layers) - 1:
                    state["selected_layer"] = max(0, len(layers) - 2)
                toast_message = f"Layer {selected_layer_idx + 1} removed"
            else:
                toast_message = "Error: At least 1 hidden layer + output required"

        if isinstance(triggered_id, str) and triggered_id == "btn-reset":
            state["loss"] = None
            state["norm_loss"] = None
            state["val_loss"] = None
            state["label"] = None
            state["current_X"] = None
            state["current_y"] = None
            state["loss_history"] = []
            state["val_loss_history"] = []
            try:
                layers = _get_layers(state)
                input_dim = len(layers[0]["neurons"][0].get("weights", [1, 1])) if layers and layers[0].get("neurons") else 2
                specs = _build_backend_specs(state, input_dim=input_dim)
                res = requests.post(f"{API_URL}/network", json={"layers": specs}, timeout=REQUEST_TIMEOUT_S)
                if res.ok:
                    new_network = res.json().get("network", {})
                    if new_network:
                        _rebuild_state_from_backend(state, new_network)
            except requests.RequestException:
                pass
            toast_message = "Weights randomized"

        if isinstance(triggered_id, str) and triggered_id == "btn-play":
            toast_message = _run_forward_pass(state)

        if isinstance(triggered_id, str) and triggered_id == "btn-next-point" and (next_point_clicks or 0) > 0:
            toast_message = _advance_to_next_point(state)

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
                        toast_message = f"Layer {selected_layer_idx + 1} · Neuron {selected_neuron_idx + 1} selected"
                    except (TypeError, ValueError):
                        pass
                elif isinstance(cd, int):
                    state["selected_layer"] = 0
                    state["selected_neuron"] = cd
                    layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
                    toast_message = f"Layer {selected_layer_idx + 1} · Neuron {selected_neuron_idx + 1} selected"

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
                        _push_single_weight(state, selected_layer_idx, selected_neuron_idx, weight_idx, neuron_weights[weight_idx])
                        toast_message = f"w{weight_idx} increased"
                    elif btn_type == "btn-minus" and trigger_prop == "n_clicks":
                        neuron_weights[weight_idx] = round(neuron_weights[weight_idx] - 0.01, 4)
                        _push_single_weight(state, selected_layer_idx, selected_neuron_idx, weight_idx, neuron_weights[weight_idx])
                        toast_message = f"w{weight_idx} decreased"
                    elif btn_type == "weight-input" and trigger_prop == "value":
                        raw_value = None
                        if isinstance(weight_inputs, list) and weight_idx < len(weight_inputs):
                            raw_value = weight_inputs[weight_idx]
                        if raw_value is not None:
                            try:
                                neuron_weights[weight_idx] = round(float(raw_value), 4)
                                _push_single_weight(state, selected_layer_idx, selected_neuron_idx, weight_idx, neuron_weights[weight_idx])
                                toast_message = f"w{weight_idx} updated"
                            except (ValueError, TypeError):
                                pass
            except (TypeError, ValueError, json.JSONDecodeError):
                pass

        # Gestion activation par couche
        layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
        if isinstance(triggered_id, str) and triggered_id == "select-activation":
            # User changed activation dropdown — update state and backend
            if selected_layer_idx < len(layers):
                current_layer = layers[selected_layer_idx]
                current_layer["activation"] = activation
                state["activation_value"] = activation
                _backend_update_activation(selected_layer_idx, activation)
        elif selected_layer_idx < len(layers):
            # Reading activation from the selected layer (e.g. after clicking a neuron)
            activation = layers[selected_layer_idx].get("activation", "sigmoid").lower()
            state["activation_value"] = activation

        layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)

        if selected_layer_idx >= len(layers) or not layers[selected_layer_idx].get("neurons"):
            # État de secours si pas de couche/neurone
            weight_rows = []
            neuron_title = "Aucun neurone"
            gradient = None
        else:
            neuron = layers[selected_layer_idx]["neurons"][selected_neuron_idx]
            weights = neuron.get("weights", [])
            gradient = neuron.get("gradient")  # dict {"dW": [...], "db": float} or None

            dw_list = gradient.get("dW", []) if isinstance(gradient, dict) else []
            weight_rows = []
            for i, w in enumerate(weights):
                dw_i = _safe_float(dw_list[i], 0.0) if i < len(dw_list) else None
                weight_rows.append(make_weight_row(i, w, dw_i, bool(gradient_toggle)))
            neuron_title = f"L{selected_layer_idx + 1} · N{selected_neuron_idx + 1}"

        loss_badge = make_loss_badge(state.get("norm_loss"))
        val_loss_badge = make_loss_badge(state.get("val_loss"))

        show_grad = bool(gradient_toggle)
        if show_grad and gradient is not None and isinstance(gradient, dict):
            grad_html = html.Div()
        elif show_grad:
            # Gradient enabled mais pas encore calculé
            grad_html = html.Span("Run an iteration\nto see the gradient.", style={"color": "#888", "fontSize": "11px"})
        else:
            grad_html = html.Span("Check the gradient box\nto see indications.", style={"color": "#555", "fontSize": "11px"})

        state["last_update"] = _now_hms()
        state["notification"] = toast_message

        loss_history_fig = _loss_history_figure(state)

        if isinstance(triggered_id, str) and triggered_id in ("btn-play", "btn-gen-dataset", "btn-next-point"):
            moons_fig = _moons_figure(state)
        else:
            moons_fig = no_update

        # Build label display — show only current label
        current_lbl = state.get("label")
        label_display = html.Span(
            str(current_lbl) if current_lbl is not None else "?",
            style={
                "fontSize": "28px",
                "fontFamily": "Space Mono",
                "color": "#e0e0e0",
                "fontWeight": "700",
            },
        )

        return (
            state,
            weight_rows,
            neuron_title,
            label_display,
            loss_badge,
            val_loss_badge,
            grad_html,
            loss_history_fig,
            toast_class,
            state.get("notification", "Prêt"),
            activation,
            moons_fig,
        )

    # ---- Adaptation UI selon le dataset ----

    @app.callback(
        Output("select-loss", "value"),
        Output("moons-card", "style"),
        Output("dataset-graph-label", "children"),
        Input("select-dataset", "value"),
        prevent_initial_call=False,
    )
    def adapt_ui_to_dataset(dataset_type):
        labels = {"moons": "2 MOONS", "blobs": "BLOBS", "california": "CALIFORNIA"}
        label = labels.get(dataset_type, "DATASET")
        if dataset_type == "california":
            return "MSE", {"display": "none", "padding": "6px 4px"}, label
        return "BinaryCrossEntropy", {"padding": "6px 4px"}, label

    # ---- Modal historique des poids ----

    @app.callback(
        Output("weight-history-modal", "className"),
        Input("btn-weight-history", "n_clicks"),
        Input("btn-close-weight-modal", "n_clicks"),
        prevent_initial_call=True,
    )
    def toggle_weight_modal(open_clicks, close_clicks):
        trigger = callback_context.triggered[0]["prop_id"] if callback_context.triggered else ""
        return "weight-modal-overlay" if "btn-weight-history" in trigger else "weight-modal-overlay hidden"

    @app.callback(
        Output("weight-history-slider", "max"),
        Output("weight-history-slider", "marks"),
        Output("weight-history-slider", "value"),
        Output("weight-modal-step-info", "children"),
        Output("weight-history-graph", "figure"),
        Output("weight-history-graph", "style"),
        Output("weight-history-moons-graph", "figure"),
        Output("weight-history-moons-graph", "style"),
        Input("btn-weight-history", "n_clicks"),
        State("select-dataset", "value"),
        prevent_initial_call=True,
    )
    def load_weight_history(n_clicks, dataset_type):
        """À l'ouverture : configure le slider ET affiche la dernière itération."""
        is_regression = dataset_type == "california"
        moons_style = {"display": "none"} if is_regression else {"width": "100%", "height": "260px"}
        graph_hidden = {"display": "none"}
        graph_visible = {"width": "100%"}

        try:
            r = requests.get(f"{API_URL}/network/history/weights", timeout=REQUEST_TIMEOUT_S)
            r.raise_for_status()
            history = r.json().get("weight_history", [])
        except requests.RequestException:
            return 0, {}, 0, "Backend indisponible.", go.Figure(), graph_hidden, go.Figure(), {"display": "none"}

        n = len(history)
        if n == 0:
            return 0, {}, 0, "Pas d'itération lancée — appuyez sur ▶ pour commencer.", go.Figure(), graph_hidden, go.Figure(), {"display": "none"}

        step = max(1, n // 10)
        marks = {i + 1: str(i + 1) for i in range(0, n, step)}
        marks[n] = str(n)
        fig, info = _build_weight_figure(history, n - 1)
        moons_fig = go.Figure() if is_regression else _build_moons_from_snapshot(history[n - 1])
        return n, marks, n, info, fig, graph_visible, moons_fig, moons_style

    @app.callback(
        Output("weight-history-graph", "figure", allow_duplicate=True),
        Output("weight-history-graph", "style", allow_duplicate=True),
        Output("weight-modal-step-info", "children", allow_duplicate=True),
        Output("weight-history-moons-graph", "figure", allow_duplicate=True),
        Input("weight-history-slider", "value"),
        State("select-dataset", "value"),
        prevent_initial_call=True,
    )
    def update_weight_history_figure(step_idx, dataset_type):
        """Met à jour la figure quand le slider bouge."""
        is_regression = dataset_type == "california"

        try:
            r = requests.get(f"{API_URL}/network/history/weights", timeout=REQUEST_TIMEOUT_S)
            r.raise_for_status()
            history = r.json().get("weight_history", [])
        except requests.RequestException:
            return go.Figure(), {"display": "none"}, "Backend indisponible.", go.Figure()

        n = len(history)
        if n == 0 or step_idx is None:
            return go.Figure(), {"display": "none"}, "Aucune itération effectuée.", go.Figure()

        idx = int(step_idx) - 1  # slider 1-based → index 0-based
        idx = max(0, min(idx, n - 1))
        fig, info = _build_weight_figure(history, idx)
        moons_fig = go.Figure() if is_regression else _build_moons_from_snapshot(history[idx])
        return fig, {"width": "100%"}, info, moons_fig

    # Clientside callback to toggle val-loss visibility (no server roundtrip)
    app.clientside_callback(
        """
        function(n_clicks) {
            var container = document.getElementById('val-loss-container');
            var btn = document.getElementById('btn-toggle-val-loss');
            if (!container || !btn) { return window.dash_clientside.no_update; }

            if (n_clicks % 2 === 1) {
                container.classList.add('val-loss-hidden');
                btn.classList.add('toggled-off');
                btn.title = 'Show validation loss';
            } else {
                container.classList.remove('val-loss-hidden');
                btn.classList.remove('toggled-off');
                btn.title = 'Hide validation loss';
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("btn-toggle-val-loss", "className"),
        Input("btn-toggle-val-loss", "n_clicks"),
        prevent_initial_call=True,
    )

    # ---- Callbacks pour la modale du Dataset ----

    @app.callback(
        Output("dataset-modal", "className"),
        Input("moons-card", "n_clicks"),
        Input("btn-close-dataset-modal", "n_clicks"),
        State("dataset-modal", "className"),
        prevent_initial_call=True,
    )
    def toggle_dataset_modal(n1, n2, current_class):
        """Gère l'ouverture et la fermeture de la modale du jeu de données."""
        ctx = callback_context
        if not ctx.triggered:
            return current_class
        
        if "hidden" in current_class:
            return "dataset-modal-overlay"
        else:
            return "dataset-modal-overlay hidden"

    @app.callback(
        Output("modal-dataset-graph", "figure"),
        Input("dataset-modal", "className"),
        Input("moons-graph", "figure"),
        State("store-state", "data"),
        prevent_initial_call=True,
    )
    def sync_modal_graph(modal_class, base_fig, state):
        """Synchronise le graphique de la modale avec l'état actuel du réseau."""
        if "hidden" in modal_class:
            return no_update
        # On génère une version interactive et agrandie pour la modale
        return _moons_figure(state, is_modal=True)

    # ---- Callbacks pour la modale de l'Historique Loss ----

    @app.callback(
        Output("loss-modal", "className"),
        Input("loss-history-card", "n_clicks"),
        Input("btn-close-loss-modal", "n_clicks"),
        State("loss-modal", "className"),
        prevent_initial_call=True,
    )
    def toggle_loss_modal(n1, n2, current_class):
        """Gère l'ouverture et la fermeture de la modale d'historique de perte."""
        ctx = callback_context
        if not ctx.triggered:
            return current_class
        
        if "hidden" in current_class:
            return "dataset-modal-overlay"
        else:
            return "dataset-modal-overlay hidden"

    @app.callback(
        Output("modal-loss-graph", "figure"),
        Input("loss-modal", "className"),
        Input("store-state", "data"),
        prevent_initial_call=True,
    )
    def update_modal_loss_graph(modal_class, state):
        """Met à jour le graphique complet de l'historique de perte dans la modale."""
        if "hidden" in modal_class:
            return no_update
        return _loss_history_figure(state, full_history=True)
