"""Callbacks Dash de NeuralMythBuster."""

import json
import random
import numpy as np
import requests

from datetime import datetime

import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback_context, html

from src.interface.web_components import make_loss_badge, make_weight_row
from src.interface.web_network import build_network_figure
from src.backend.state_manager import get_mlp


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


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


# TODO faire une itération (prediction + loss + historique)
def _run_iteration(state: dict)->str:
    # print("Running iteration")
    # mlp = get_mlp()
    # print(mlp.to_dict())
    # # if mlp is None:
    # #     return "No network configured"

    # X = [[0, 1], [1, 0]]
    # res = requests.post("http://127.0.0.1:8000/network/predict", json={"X" : X})
    # print(res.json()["predictions"])


    # # lr = state.get("learning_rate", 0.1)

    # # print(res)
    return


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

def _select_neuron(state:dict, click_data:dict)->tuple[list[dict], int, int, str]:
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

        return layers, selected_layer_idx, selected_neuron_idx, toast_message


def _reset(state: dict)->str:
    state["loss"] = 0.003746
    state["norm_loss"] = 0.003746
    state["label"] = 1
    state["loss_history"] = [0.95, 0.72, 0.54, 0.38, 0.22, 0.12, 0.06, 0.02, 0.008, 0.004]
    return "État réinitialisé"

# TODO ajouter le pacth des poids
def _change_weight(state:dict, trigger, weight_inputs:list[float])->str:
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
                neuron_weights[weight_idx] = round(neuron_weights[weight_idx] + 0.01, 2)
                toast_message = f"w{weight_idx} augmenté"
            elif btn_type == "btn-minus" and trigger_prop == "n_clicks":
                neuron_weights[weight_idx] = round(neuron_weights[weight_idx] - 0.01, 2)
                toast_message = f"w{weight_idx} diminué"
            elif btn_type == "weight-input" and trigger_prop == "value":
                raw_value = None
                if isinstance(weight_inputs, list) and weight_idx < len(weight_inputs):
                    raw_value = weight_inputs[weight_idx]
                if raw_value is not None:
                    neuron_weights[weight_idx] = round(float(raw_value), 2)
                    toast_message = f"w{weight_idx} édité"
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    return toast_message

def _display_gradient(condition:bool, gradient):
    if condition:
        direction = "tourner +" if gradient > 0 else "tourner −"
        grad_html = html.Div(
            [
                html.Span(f"∇ = {gradient:.4f}", style={"color": "#3498db" if gradient > 0 else "#e74c3c"}),
                html.Br(),
                html.Span(direction, style={"color": "#888"}),
            ]
        )
    else:
        grad_html = html.Span("Activer le gradient\npour voir les indications.", style={"color": "#555"})
    return grad_html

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
        Output("btn-auto", "children"),
        Output("auto-interval", "disabled"),
        Output("auto-interval", "interval"),
        Input("network-graph", "clickData"),
        Input("btn-play", "n_clicks"),
        Input("btn-auto", "n_clicks"),
        Input("btn-reset", "n_clicks"),
        Input("auto-interval", "n_intervals"),
        Input({"type": "btn-plus", "index": ALL}, "n_clicks"),
        Input({"type": "btn-minus", "index": ALL}, "n_clicks"),
        Input({"type": "weight-input", "index": ALL}, "value"),
        Input("toggle-gradient", "value"),
        Input("select-activation", "value"),
        Input("select-loss", "value"),
        Input("speed-slider", "value"),
        State("store-state", "data"),
        prevent_initial_call=False,
    )
    def handle_interactions(
        click_data,
        play_clicks,
        auto_clicks,
        reset_clicks,
        auto_ticks,
        plus_clicks,
        minus_clicks,
        weight_inputs,
        gradient_toggle,
        activation,
        loss_fn,
        speed_ms,
        state,
    ):
        """Gestionnaire principal des interactions UI."""
        _ = (
            play_clicks,
            auto_clicks,
            reset_clicks,
            auto_ticks,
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
        state["activation"] = activation
        state["loss_fn"] = loss_fn
        state["interval_ms"] = int(speed_ms or state.get("interval_ms", 900))

        toast_message = "Prêt"
        toast_class = "feedback-toast"

        # Activation automatic mode
        if isinstance(triggered_id, str) and triggered_id == "btn-auto":
            state["auto_run"] = not state.get("auto_run", False)
            toast_message = "Auto-run activé" if state["auto_run"] else "Auto-run désactivé"

        # Reset the loss history
        if isinstance(triggered_id, str) and triggered_id == "btn-reset":
            toast_message = _reset(state)

        # Run an iteration
        if isinstance(triggered_id, str) and triggered_id in {"btn-play", "auto-interval"}:
            # _simulate_iteration(state)
            _run_iteration(state)
            toast_message = "Itération exécutée"

        # Select a neuron on the graph
        if "network-graph.clickData" in trigger and click_data:
            layers,
            selected_layer_idx,
            selected_neuron_idx,
            toast_message = _select_neuron(state, click_data)

        # Patch a weight of a selected neuron
        if trigger.startswith("{"):
            toast_message = _change_weight(state, trigger, weight_inputs)


        layers, selected_layer_idx, selected_neuron_idx = _normalize_selection(state)
        neuron = layers[selected_layer_idx]["neurons"][selected_neuron_idx]
        weights = neuron.get("weights", [])
        gradient = neuron.get("gradient")
        show_grad = state.get("show_gradient")

        weight_rows = [make_weight_row(i, w, gradient, show_grad) for i, w in enumerate(weights)]
        loss_badge = make_loss_badge(state["norm_loss"])

        # Change displaying of the gradient if necessary
        grad_html = _display_gradient(show_grad and gradient is not None, gradient)

        state["last_update"] = _now_hms()
        state["notification"] = toast_message

        loss_history_fig = _loss_history_figure(state)
        auto_label = "Auto: ON" if state.get("auto_run") else "Auto: OFF"
        auto_disabled = not state.get("auto_run", False)

        return (
            state,
            weight_rows,
            f"L{selected_layer_idx + 1} · N{selected_neuron_idx + 1}",
            str(state["label"]),
            loss_badge,
            grad_html,
            loss_history_fig,
            toast_class,
            state.get("notification", "Prêt"),
            auto_label,
            auto_disabled,
            state.get("interval_ms", 900),
        )
