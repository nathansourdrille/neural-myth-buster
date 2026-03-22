"""État mock de l'interface web NeuralMythBuster."""

MOCK_STATE = {
    "label": 1,
    "loss": 0.003746,
    "norm_loss": 0.003746,
    "layers": [
        {
            "id": 1,
            "neurons": [
                {"id": 1, "weights": [0.62], "bias": 0.1, "gradient": None},
                {"id": 2, "weights": [1.20], "bias": -0.3, "gradient": None},
                {"id": 3, "weights": [0.88], "bias": 0.0, "gradient": None},
                {"id": 4, "weights": [-0.33], "bias": 0.5, "gradient": None},
            ],
        }
    ],
    "selected_layer": 0,
    "selected_neuron": 0,
    "show_gradient": True,
    "activation": "sigmoid",
    "loss_fn": "BinaryCrossEntropy",
    "loss_history": [0.95, 0.72, 0.54, 0.38, 0.22, 0.12, 0.06, 0.02, 0.008, 0.004],
    "auto_run": False,
    "interval_ms": 900,
    "notification": "Prêt",
}

DEFAULT_STATE = {
    "label": 1,
    "loss": 0,
    "norm_loss": 0,
    "layers": [],
    "selected_layer": 0,
    "selected_neuron": 0,
    "show_gradient": False,
    "activation": "sigmoid",
    "loss_fn": "BinaryCrossEntropy",
    "loss_history": [],
    "auto_run": False,
    "interval_ms": 900,
    "notification": "Prêt",
}