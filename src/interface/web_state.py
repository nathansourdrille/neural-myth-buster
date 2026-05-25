"""État de l'interface web NeuralMythBuster.
 
Ce module définit la structure de l'état de l'application Dash (le "state")
et fournit des outils pour convertir les objets du backend (MLP) en dictionnaires
compatibles avec l'interface.

Structure de l'état :
  - DEFAULT_STATE   : état vierge, champs vides (pas de réseau encore)
  - MOCK_STATE      : exemple préchargé pour le développement
  - make_mlp_state  : construit un état complet depuis un MultipleLayerPerceptron
  - init_state      : point d'entrée — retourne l'état initial au démarrage
"""
 
# ---------------------------------------------------------------------------
# Reference values
# ---------------------------------------------------------------------------
 
ACTIVATION_OPTIONS = ["sigmoid", "relu", "tanh"]
LOSS_OPTIONS = ["BinaryCrossEntropy", "MSE"]
 
DEFAULT_ACTIVATION = "sigmoid"
DEFAULT_LOSS = "BinaryCrossEntropy"
 
# ---------------------------------------------------------------------------
# DEFAULT_STATE — blank state, no network built
# ---------------------------------------------------------------------------
 
DEFAULT_STATE: dict = {
    # Network data (empty at startup)
    "label": None,
    "loss": None,
    "norm_loss": None,
    "loss_history": [],          # Empty history
    "layers": [],                # No layer
    # UI Selection
    "selected_layer": 0,
    "selected_neuron": 0,
    # Global parameters
    "loss_fn": DEFAULT_LOSS,
    "show_gradient": False,
    "auto_run": False,
    "interval_ms": 900,
    "notification": "No network. Configure your MLP below.",
    # Indicator: is network initialized?
    "initialized": False,
    "val_loss": None,
    "val_loss_history": [],
    "show_val_loss": True,
}
 
# ---------------------------------------------------------------------------
# MOCK_STATE — demo state (development)
# Each layer has its own "activation" field
# ---------------------------------------------------------------------------
 
MOCK_STATE: dict = {
    "label": 1,
    "loss": 0.003746,
    "norm_loss": 0.003746,
    "loss_history": [0.95, 0.72, 0.54, 0.38, 0.22, 0.12, 0.06, 0.02, 0.008, 0.004],
    "layers": [
        {
            "id": 0,
            "activation": "sigmoid",          # activation specific to this layer
            "neurons": [
                {"id": 0, "weights": [0.62], "bias": 0.1,  "gradient": None},
                {"id": 1, "weights": [1.20], "bias": -0.3, "gradient": None},
                {"id": 2, "weights": [0.88], "bias": 0.0,  "gradient": None},
                {"id": 3, "weights": [-0.33], "bias": 0.5, "gradient": None},
            ],
        },
        {
            "id": 1,
            "activation": "relu",             # different activation per layer
            "neurons": [
                {"id": 0, "weights": [0.5, -0.2, 0.8, 0.1], "bias": 0.0, "gradient": None},
                {"id": 1, "weights": [-0.3, 0.9, 0.4, 0.2], "bias": 0.1, "gradient": None},
            ],
        },
    ],
    "selected_layer": 0,
    "selected_neuron": 0,
    "show_gradient": False,
    "loss_fn": DEFAULT_LOSS,
    "auto_run": False,
    "interval_ms": 900,
    "notification": "Ready",
    "initialized": True,
}
 
 
# ---------------------------------------------------------------------------
# Helpers — building state from a backend object
# ---------------------------------------------------------------------------
 
def _layer_to_dict(layer_obj, layer_idx: int) -> dict:
    """
    Converts a NeuralLayer object into a dictionary compatible with UI state.

    Args:
        layer_obj: The backend layer object (NeuralLayer).
        layer_idx (int): The index of the layer.

    Returns:
        dict: A dictionary representing the layer for the frontend.
    """
    activation_name = DEFAULT_ACTIVATION
    if hasattr(layer_obj, "activation") and layer_obj.activation is not None:
        act = layer_obj.activation
        if isinstance(act, str):
            activation_name = act
        elif hasattr(act, "__class__"):
            activation_name = act.__class__.__name__.lower()
 
    neurons = []
    neuron_list = getattr(layer_obj, "neurons", [])
    for neuron_idx, neuron_obj in enumerate(neuron_list):
        w = getattr(neuron_obj, "poids_w", None)
        weights = list(w) if w is not None else []
        neurons.append({
            "id": neuron_idx,
            "weights": [round(float(x), 4) for x in weights],
            "bias": round(float(getattr(neuron_obj, "bias", 0.0)), 4),
            "gradient": None,
        })
 
    return {
        "id": layer_idx,
        "activation": activation_name,
        "neurons": neurons,
    }
 
 
def make_mlp_state(mlp) -> dict:
    """
    Builds a complete UI state from a MultipleLayerPerceptron.
    
    The MLP is assumed to expose:
      - mlp.layers  : list[NeuralLayer]
      - mlp.loss_function : Loss object (optional)
      - mlp.loss_history  : list[float] (optional)

    Args:
        mlp: The backend MLP object.

    Returns:
        dict: The complete state ready for the Dash interface.
    """
    layers_dict = []
    layer_list = getattr(mlp, "layers", None) or [getattr(mlp, "hidden", None)]
    layer_list = [l for l in layer_list if l is not None]
 
    for idx, layer_obj in enumerate(layer_list):
        layers_dict.append(_layer_to_dict(layer_obj, idx))
 
    loss_fn_name = DEFAULT_LOSS
    if hasattr(mlp, "loss_function") and mlp.loss_function is not None:
        loss_fn_name = mlp.loss_function.__class__.__name__
 
    return {
        "label": None,
        "loss": None,
        "norm_loss": None,
        "loss_history": list(getattr(mlp, "loss_history", [])),
        "layers": layers_dict,
        "selected_layer": 0,
        "selected_neuron": 0,
        "show_gradient": False,
        "loss_fn": loss_fn_name,
        "auto_run": False,
        "interval_ms": 900,
        "notification": "Network loaded — ready.",
        "initialized": True,
    }
 
 
# ---------------------------------------------------------------------------
# init_state — entry point on application startup
# ---------------------------------------------------------------------------
 
def init_state(mlp=None) -> dict:
    """
    Returns the initial application state.
    
    - If an MLP object is provided: builds state from this object.
    - Otherwise: tries to retrieve existing MLP via state_manager or creates a default one.
      This approach allows having a functional network even without an immediate external backend.

    Args:
        mlp: Optional MLP object.

    Returns:
        dict: Initial state for Dash.
    """
    if mlp is not None:
        return make_mlp_state(mlp)
 
    # Create network directly in memory (same process as backend)
    # Note: these imports are done here to avoid circular dependencies at startup.
    from src.backend.nn_core import DenseLayerVectorized, MultiLayerPerceptron, Sigmoid, ReLU
    from src.backend.state_manager import set_mlp, get_mlp
 
    # Reuse existing MLP if there is one
    existing = get_mlp()
    if existing is not None:
        new_mlp = existing
    else:
        # Default network configuration (2 inputs, hidden layers of 4 and 2, 1 output)
        default_layers = [
            DenseLayerVectorized(n_in=2, n_out=4, activation=Sigmoid()),
            DenseLayerVectorized(n_in=4, n_out=2, activation=Sigmoid()),
            DenseLayerVectorized(n_in=2, n_out=1, activation=Sigmoid()),
        ]
        new_mlp = MultiLayerPerceptron(default_layers)
        set_mlp(new_mlp)
 
    # Build UI state from actual MLP object
    layers = []
    for i, layer_obj in enumerate(new_mlp.layers):
        layer_dict = layer_obj.to_dict()
        layers.append({
            "id": i,
            "activation": layer_dict["activation"].lower(),
            "neurons": [
                {
                    "id": n["id"],
                    "weights": [round(float(w), 4) for w in n["weights"]],
                    "bias": round(float(n["biase"]), 4),
                    "gradient": n.get("gradient"),
                }
                for n in layer_dict["neurons"]
            ],
        })
 
    return {
        "label": None,
        "loss": None,
        "norm_loss": None,
        "loss_history": [],
        "layers": layers,
        "selected_layer": 0,
        "selected_neuron": 0,
        "show_gradient": False,
        "loss_fn": DEFAULT_LOSS,
        "auto_run": False,
        "interval_ms": 900,
        "notification": "Real weights loaded.",
        "initialized": True,
        "show_val_loss": True,
    }
