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
# Valeurs de référence
# ---------------------------------------------------------------------------
 
ACTIVATION_OPTIONS = ["sigmoid", "relu", "tanh"]
LOSS_OPTIONS = ["BinaryCrossEntropy", "MSE"]
 
DEFAULT_ACTIVATION = "sigmoid"
DEFAULT_LOSS = "BinaryCrossEntropy"
 
# ---------------------------------------------------------------------------
# DEFAULT_STATE — état vierge, aucun réseau construit
# ---------------------------------------------------------------------------
 
DEFAULT_STATE: dict = {
    # Données réseau (vides au démarrage)
    "label": None,
    "loss": None,
    "norm_loss": None,
    "loss_history": [],          # Historique vide
    "layers": [],                # Aucune couche
    # Sélection UI
    "selected_layer": 0,
    "selected_neuron": 0,
    # Paramètres globaux
    "loss_fn": DEFAULT_LOSS,
    "show_gradient": False,
    "auto_run": False,
    "interval_ms": 900,
    "notification": "No network. Configure your MLP below.",
    # Indicateur : le réseau est-il initialisé ?
    "initialized": False,
    "val_loss": None,
    "val_loss_history": [],
    "show_val_loss": True,
}
 
# ---------------------------------------------------------------------------
# MOCK_STATE — état de démonstration (développement)
# Chaque layer possède son propre champ "activation"
# ---------------------------------------------------------------------------
 
MOCK_STATE: dict = {
    "label": 1,
    "loss": 0.003746,
    "norm_loss": 0.003746,
    "loss_history": [0.95, 0.72, 0.54, 0.38, 0.22, 0.12, 0.06, 0.02, 0.008, 0.004],
    "layers": [
        {
            "id": 0,
            "activation": "sigmoid",          # activation propre à cette couche
            "neurons": [
                {"id": 0, "weights": [0.62], "bias": 0.1,  "gradient": None},
                {"id": 1, "weights": [1.20], "bias": -0.3, "gradient": None},
                {"id": 2, "weights": [0.88], "bias": 0.0,  "gradient": None},
                {"id": 3, "weights": [-0.33], "bias": 0.5, "gradient": None},
            ],
        },
        {
            "id": 1,
            "activation": "relu",             # activation différente par couche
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
# Helpers — construction de l'état depuis un objet back-end
# ---------------------------------------------------------------------------
 
def _layer_to_dict(layer_obj, layer_idx: int) -> dict:
    """
    Convertit un objet NeuralLayer en dictionnaire compatible avec le state UI.

    Args:
        layer_obj: L'objet couche du backend (NeuralLayer).
        layer_idx (int): L'index de la couche.

    Returns:
        dict: Un dictionnaire représentant la couche pour le frontend.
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
    Construit un état UI complet à partir d'un MultipleLayerPerceptron.
    
    Le MLP est supposé exposer :
      - mlp.layers  : list[NeuralLayer]
      - mlp.loss_function : objet Loss (optionnel)
      - mlp.loss_history  : list[float] (optionnel)

    Args:
        mlp: L'objet MLP du backend.

    Returns:
        dict: L'état complet prêt pour l'interface Dash.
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
# init_state — point d'entrée au démarrage de l'application
# ---------------------------------------------------------------------------
 
def init_state(mlp=None) -> dict:
    """
    Retourne l'état initial de l'application.
    
    - Si un objet MLP est fourni : construit le state depuis cet objet.
    - Sinon : tente de récupérer le MLP existant via le state_manager ou en crée un par défaut.
      Cette approche permet d'avoir un réseau fonctionnel même sans backend externe immédiat.

    Args:
        mlp: Objet MLP optionnel.

    Returns:
        dict: L'état initial pour Dash.
    """
    if mlp is not None:
        return make_mlp_state(mlp)
 
    # Créer le réseau directement en mémoire (même processus que le backend)
    # Note : ces imports sont faits ici pour éviter les circularités au démarrage.
    from src.backend.nn_core import DenseLayerVectorized, MultiLayerPerceptron, Sigmoid, ReLU
    from src.backend.state_manager import set_mlp, get_mlp
 
    # Réutiliser le MLP existant s'il y en a déjà un
    existing = get_mlp()
    if existing is not None:
        new_mlp = existing
    else:
        # Configuration par défaut du réseau (2 entrées, couches cachées de 4 et 2, 1 sortie)
        default_layers = [
            DenseLayerVectorized(n_in=2, n_out=4, activation=Sigmoid()),
            DenseLayerVectorized(n_in=4, n_out=2, activation=Sigmoid()),
            DenseLayerVectorized(n_in=2, n_out=1, activation=Sigmoid()),
        ]
        new_mlp = MultiLayerPerceptron(default_layers)
        set_mlp(new_mlp)
 
    # Construire le state UI depuis l'objet MLP réel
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
