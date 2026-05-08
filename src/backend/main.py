"""
main.py — FastAPI entrypoint for Neural Myth Buster.

Run locally with:
    uvicorn src.backend.main:app --reload
"""

import numpy as np
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.wsgi import WSGIMiddleware
from pydantic import BaseModel
from sklearn.datasets import make_moons, make_blobs, fetch_california_housing

from src.backend.nn_core import (
    BinaryCrossEntropy,
    MeanSquaredError,
    DenseLayerVectorized,
    MultiLayerPerceptron,
    ReLU,
    Sigmoid,
    TanH
)

from src.interface.web_app import app as dash_app
from src.backend.state_manager import (
    set_mlp, get_mlp, get_dataset, set_dataset,
    get_val_dataset, set_val_dataset,
    next_sample_index, get_current_epoch, samples_remaining,
)

app = FastAPI(
    title="Neural Myth Buster API",
    version="0.1.0",
    description="Interactive API for visualising and debunking neural-network myths.",
)

# ---------------------------------------------------------------------------
# CORS — allow the frontend (any origin for now) to call the API
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Persistent network state
# Note: Using a global is perfectly fine for a local 1-user desktop tool.
# ---------------------------------------------------------------------------
mlp: MultiLayerPerceptron | None = None

# ---------------------------------------------------------------------------
# Activation & loss lookup
# ---------------------------------------------------------------------------
ACTIVATIONS = {
    "relu": ReLU,
    "sigmoid": Sigmoid,
    "tanh": TanH
}

LOSS_FUNCTIONS = {
    "bce": BinaryCrossEntropy,
    "mse": MeanSquaredError
}

# ---------------------------------------------------------------------------
# Request & Response Models
# ---------------------------------------------------------------------------

class LayerSpec(BaseModel):
    """Specification for one dense layer."""
    n_in: int
    n_out: int
    activation: str = "relu"  # key in ACTIVATIONS

class NetworkCreate(BaseModel):
    """Body for POST /network."""
    layers: list[LayerSpec]

class WeightUpdate(BaseModel):
    """Body for PATCH /network/weights."""
    layer_index: int
    weights: list[list[float]] | None = None
    biases: list[float] | None = None

class SingleWeightUpdate(BaseModel):
    """Body for PATCH /network/weights/single."""
    layer_index: int
    neuron_index: int
    weight_index: int
    value: float

class PredictRequest(BaseModel):
    """Body for POST /network/predict.

    When `y` is provided the endpoint also computes the loss and runs
    backward to populate per-neuron gradient hints (dW / db), but it
    does **not** update the weights — the user tunes them manually.
    """
    X: list[list[float]]
    y: list[list[float]] | None = None
    loss: str = "bce"

class AddNeuronRequest(BaseModel):
    """Body for POST /network/neuron/add."""
    layer_index: int

class RemoveNeuronRequest(BaseModel):
    """Body for POST /network/neuron/remove."""
    layer_index: int
    neuron_index: int

class AddLayerRequest(BaseModel):
    """Body for POST /network/layer/add."""
    after_layer_index: int
    n_neurons: int = 2
    activation: str = "sigmoid"

class RemoveLayerRequest(BaseModel):
    """Body for POST /network/layer/remove."""
    layer_index: int

class ActivationUpdate(BaseModel):
    """Body for PATCH /network/activation."""
    layer_index: int
    activation: str

# --- Response Models ---
class NetworkResponse(BaseModel):
    """ """
    status: str
    network: dict[str, Any]

class LayerUpdateResponse(BaseModel):
    """ """
    status: str
    updated_layer: dict[str, Any]

class PredictResponse(BaseModel):
    """ """
    status: str
    predictions: list[list[float]]

class WeightHistoryResponse(BaseModel):
    """ """
    status: str
    weight_history: list[Any]

class LossHistoryResponse(BaseModel):
    """ """
    status: str
    loss_history: list[float]


class DatasetCreate(BaseModel):
    """Body for POST /dataset."""
    dataset_type: str = "moons"   # "moons", "blobs", or "regression"
    n_samples: int = 200
    noise: float = 0.2
    random_state: int | None = None

class DatasetResponse(BaseModel):
    """ """
    status: str
    n_samples: int
    X: list[list[float]]
    y: list[list[float]]

class SampleResponse(BaseModel):
    """ """
    status: str
    index: int
    epoch: int
    remaining: int
    new_epoch: bool
    X: list[float]
    y: list[float]
# ---------------------------------------------------------------------------

def _log_all_weights(mlp: MultiLayerPerceptron, context: str = ""):
    """Print weights per neuron (incoming weights) to mirror the frontend.

    :param mlp: MultiLayerPerceptron:
    :param context: str:  (Default value = "")
    :param mlp: MultiLayerPerceptron: 
    :param context: str:  (Default value = "")

    """
    print(f"\n[WEIGHTS] === {context} ===")
    for i, layer in enumerate(mlp.layers):
        n_neurons = layer.W.shape[1]
        print(f"[WEIGHTS]  Layer {i} ({layer.activation.__class__.__name__}): {n_neurons} neuron(s)")
        for j in range(n_neurons):
            w_in = layer.W[:, j].tolist()
            b_val = layer.b[j]
            print(f"[WEIGHTS]    Neuron {j}: weights={w_in}, bias={b_val}")
    print(f"[WEIGHTS] === end ===\n")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# @app.get("/", tags=["health"])
# def health_check():
#     """Simple health-check / root endpoint."""
#     return {"status": "ok", "service": "neural-myth-buster"}


@app.post("/network", tags=["network"], response_model=NetworkResponse)
def create_network(body: NetworkCreate):
    """Create a new MLP from the given layer specifications.
    
    Example body:
        {"layers": [{"n_in": 2, "n_out": 4, "activation": "relu"},
                     {"n_in": 4, "n_out": 1, "activation": "sigmoid"}]}

    :param body: NetworkCreate:
    :param body: NetworkCreate: 

    """
    # global mlp

    if not body.layers:
        raise HTTPException(status_code=400, detail="layers list must not be empty")

    dense_layers = []
    for spec in body.layers:
        act_key = spec.activation.lower()
        if act_key not in ACTIVATIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown activation '{spec.activation}'. Choose from: {list(ACTIVATIONS.keys())}",
            )
        dense_layers.append(
            DenseLayerVectorized(n_in=spec.n_in, n_out=spec.n_out, activation=ACTIVATIONS[act_key]())
        )

    mlp = MultiLayerPerceptron(dense_layers)
    set_mlp(mlp)
    _log_all_weights(mlp, "POST /network — network created")
    return {
        "status": "success",
        "network": mlp.to_dict()
    }


@app.get("/network/weights", tags=["network"])
def get_current_weights():
    """ """
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")
    _log_all_weights(mlp, "GET /network/weights")
    return {
        "status": "success",
        "network": mlp.to_dict(),
    }


@app.patch("/network/weights", tags=["network"], response_model=LayerUpdateResponse)
def update_weights(body: WeightUpdate):
    """Update the weights and/or biases of a specific layer.
    
    Send a JSON body with:
        - layer_index: int  (0-based)
        - weights: [[...], ...]  (optional, shape must match)
        - biases: [...]          (optional, shape must match)

    :param body: WeightUpdate:
    :param body: WeightUpdate: 

    """
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")

    if body.layer_index < 0 or body.layer_index >= len(mlp.layers):
        raise HTTPException(
            status_code=400,
            detail=f"layer_index must be between 0 and {len(mlp.layers) - 1}",
        )

    layer = mlp.layers[body.layer_index]

    if body.weights is not None:
        new_W = np.array(body.weights)
        if new_W.shape != layer.W.shape:
            raise HTTPException(
                status_code=400,
                detail=f"weights shape {new_W.shape} does not match layer shape {layer.W.shape}",
            )
        layer.W = new_W

    if body.biases is not None:
        new_b = np.array(body.biases)
        if new_b.shape != layer.b.shape:
            raise HTTPException(
                status_code=400,
                detail=f"biases shape {new_b.shape} does not match layer shape {layer.b.shape}",
            )
        layer.b = new_b

    _log_all_weights(mlp, f"PATCH /network/weights — layer {body.layer_index} updated")
    return {
        "status": "success",
        "updated_layer": layer.to_dict(),
    }


@app.patch("/network/weights/single", tags=["network"])
def update_single_weight(body: SingleWeightUpdate):
    """Update a single weight in the network.
    
    Send a JSON body with:
        - layer_index: int   (0-based)
        - neuron_index: int  (0-based, column in W)
        - weight_index: int  (0-based, row in W)
        - value: float       (new weight value)

    :param body: SingleWeightUpdate:
    :param body: SingleWeightUpdate: 

    """
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")

    if body.layer_index < 0 or body.layer_index >= len(mlp.layers):
        raise HTTPException(
            status_code=400,
            detail=f"layer_index must be between 0 and {len(mlp.layers) - 1}",
        )

    layer = mlp.layers[body.layer_index]

    if body.weight_index < 0 or body.weight_index >= layer.W.shape[0]:
        raise HTTPException(
            status_code=400,
            detail=f"weight_index must be between 0 and {layer.W.shape[0] - 1}",
        )

    if body.neuron_index < 0 or body.neuron_index >= layer.W.shape[1]:
        raise HTTPException(
            status_code=400,
            detail=f"neuron_index must be between 0 and {layer.W.shape[1] - 1}",
        )

    old_value = float(layer.W[body.weight_index, body.neuron_index])
    layer.W[body.weight_index, body.neuron_index] = body.value

    print(f"[WEIGHTS] PATCH single — layer {body.layer_index}, "
          f"neuron {body.neuron_index}, weight {body.weight_index}: "
          f"{old_value:.6f} → {body.value:.6f}")
    _log_all_weights(mlp, "PATCH /network/weights/single")

    return {
        "status": "success",
        "updated_weight": {
            "layer_index": body.layer_index,
            "neuron_index": body.neuron_index,
            "weight_index": body.weight_index,
            "old_value": old_value,
            "new_value": body.value,
        },
    }


# ---------------------------------------------------------------------------
# Prediction Routes
# ---------------------------------------------------------------------------

@app.post("/network/predict", tags=["training"])
def predict(body: PredictRequest):
    """
    Run a forward pass on the current network.

    - If only ``X`` is provided → pure inference (predictions only).
    - If ``y`` is also provided → also computes the loss and runs backward
      to populate gradient hints, but does **not** update the weights."""
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")

    X = np.array(body.X)
    y_pred = mlp.forward(X)

    result: dict = {
        "status": "success",
        "predictions": y_pred.tolist(),
    }

    # When ground-truth labels are supplied, compute loss + gradient hints
    if body.y is not None:
        loss_key = body.loss.lower()
        if loss_key not in LOSS_FUNCTIONS:
            raise HTTPException(status_code=400, detail=f"Unknown loss '{body.loss}'.")

        y_true = np.array(body.y)
        loss_fn = LOSS_FUNCTIONS[loss_key]()
        loss_val = loss_fn.forward(y_pred, y_true)
        dLoss = loss_fn.backward()
        mlp.backward(dLoss)  # populate dW/db for gradient hints — NO step()

        result["loss"] = float(loss_val)
        result["network"] = mlp.to_dict()

        # Snapshot des poids + loss + grille de décision pour l'historique
        snapshot = mlp._snapshot_weights()
        snapshot["loss"] = float(loss_val)
        X_data, y_data = get_dataset()
        if X_data is not None and len(X_data) > 0:
            x_pad, y_pad = 0.3, 0.3
            xx = np.linspace(float(X_data[:, 0].min()) - x_pad, float(X_data[:, 0].max()) + x_pad, 50)
            yy = np.linspace(float(X_data[:, 1].min()) - y_pad, float(X_data[:, 1].max()) + y_pad, 50)
            grid_x, grid_y = np.meshgrid(xx, yy)
            grid_flat = np.column_stack([grid_x.ravel(), grid_y.ravel()])
            Z = mlp.forward(grid_flat).reshape(grid_x.shape)
            snapshot["grid"] = {
                "xx": xx.tolist(),
                "yy": yy.tolist(),
                "Z": Z.tolist(),
                "X": X_data.tolist(),
                "y": y_data[:, 0].tolist() if y_data.ndim == 2 else y_data.tolist(),
            }
        mlp.weight_history.append(snapshot)

        _log_all_weights(mlp, "POST /network/predict — forward + gradients (no weight update)")

    return result


# ---------------------------------------------------------------------------
# Dataset Routes
# ---------------------------------------------------------------------------

@app.post("/dataset", tags=["dataset"], response_model=DatasetResponse)
def create_dataset(body: DatasetCreate):
    """
    Generate a 2-D dataset and store it for per-sample training.

    Supported dataset_type values:
        - "moons"      — sklearn make_moons (binary classification)
        - "blobs"      — sklearn make_blobs with 2 centres (binary classification)
        - "california_housing" — sklearn california_housing (regression)
    Generate a 2-D moons dataset and store it for per-sample training.
    """

    ds_type = body.dataset_type.lower()

    if ds_type == "moons":
        X, y = make_moons(n_samples=body.n_samples, noise=body.noise,
                          random_state=body.random_state)
        print("Generated moons dataset with shape: ", X.shape, y.shape)
        y = y.reshape(-1, 1).astype(float)

    elif ds_type == "blobs":
        X, y = make_blobs(n_samples=body.n_samples, centers=2, n_features=2,
                          cluster_std=max(0.1, body.noise * 3),
                          random_state=body.random_state)
        # Normalize to [-1, 1] so display always looks clean
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        print("Generated blobs dataset with shape: ", X.shape, y.shape)
        y = y.reshape(-1, 1).astype(float)

    elif ds_type == "california":
        california_housing = fetch_california_housing()
        X_full = california_housing.data[:, :2]  
        y_full = california_housing.target 

        # Normalisation
        X_full = (X_full - X_full.min(axis=0)) / (X_full.max(axis=0) - X_full.min(axis=0))

        y_min, y_max = y_full.min(), y_full.max()
        y_full = (y_full - y_min) / (y_max - y_min)

        rng = np.random.default_rng(body.random_state)
        n = min(body.n_samples, len(X_full))
        indices = rng.choice(len(X_full), size=n, replace=False)
        
        X = X_full[indices]
        y = y_full[indices].reshape(-1, 1)
        print("Generated california dataset with shape: ", X_full.shape, y_full.shape)


    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown dataset_type '{body.dataset_type}'. Choose from: moons, blobs, california",
        )

    # 80/20 train/val split
    n_total = len(X)
    n_val = max(1, int(n_total * 0.2))
    rng_split = np.random.default_rng(body.random_state)
    perm = rng_split.permutation(n_total)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    set_dataset(X_train, y_train)
    set_val_dataset(X_val, y_val)

    # Reset weight history so a new dataset starts with a clean slate
    try:
        mlp = get_mlp()
        mlp.weight_history = []
        mlp.loss_history = []
    except Exception:
        pass

    return {
        "status": "success",
        "n_samples": len(X_train),
        "n_val": len(X_val),
        "X": X_train.tolist(),
        "y": y_train.tolist(),
    }


@app.get("/dataset", tags=["dataset"], response_model=DatasetResponse)
def get_dataset_route():
    """ """
    X, y = get_dataset()
    if X is None:
        raise HTTPException(status_code=404, detail="No dataset generated yet. POST /dataset first.")
    return {
        "status": "success",
        "n_samples": len(X),
        "X": X.tolist(),
        "y": y.tolist(),
    }


@app.get("/dataset/sample", tags=["dataset"], response_model=SampleResponse)
def get_next_sample():
    """ """
    X, y = get_dataset()
    if X is None:
        raise HTTPException(status_code=404, detail="No dataset generated yet. POST /dataset first.")
    idx, epoch, new_epoch = next_sample_index()
    return {
        "status": "success",
        "index": idx,
        "epoch": epoch,
        "remaining": samples_remaining(),
        "new_epoch": new_epoch,
        "X": X[idx].tolist(),
        "y": y[idx].tolist(),
    }


@app.get("/dataset/validation_loss", tags=["dataset"])
def get_validation_loss(loss: str = "bce"):
    """Compute the loss on the entire validation set (forward-only, no weight update).

    IMPORTANT: We save and restore each layer's cached forward-pass state
    (self.X, self.y, and activation caches) so that gradient hints from the
    training data point are not corrupted.
    """
    mlp = get_mlp()
    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet.")

    X_val, y_val = get_val_dataset()
    if X_val is None or y_val is None:
        raise HTTPException(status_code=404, detail="No validation set available.")

    loss_key = loss.lower()
    if loss_key not in LOSS_FUNCTIONS:
        raise HTTPException(status_code=400, detail=f"Unknown loss '{loss}'.")

    # Save cached forward-pass state from each layer
    saved = []
    for layer in mlp.layers:
        cache = {
            "X": getattr(layer, "X", None),
            "y": getattr(layer, "y", None),
        }
        # Save activation caches (Sigmoid stores .out, ReLU stores .mask)
        act = layer.activation
        if hasattr(act, "out"):
            cache["act_out"] = act.out
        if hasattr(act, "mask"):
            cache["act_mask"] = act.mask
        saved.append(cache)

    # Forward pass on validation set
    y_pred = mlp.forward(X_val)
    loss_fn = LOSS_FUNCTIONS[loss_key]()
    val_loss = loss_fn.forward(y_pred, y_val)

    # Restore cached forward-pass state
    for layer, cache in zip(mlp.layers, saved):
        if cache["X"] is not None:
            layer.X = cache["X"]
        if cache["y"] is not None:
            layer.y = cache["y"]
        act = layer.activation
        if "act_out" in cache:
            act.out = cache["act_out"]
        if "act_mask" in cache:
            act.mask = cache["act_mask"]

    return {
        "status": "success",
        "val_loss": float(val_loss),
        "n_val": len(X_val),
    }


# ---------------------------------------------------------------------------
# History Routes
# ---------------------------------------------------------------------------

@app.get("/network/history/weights", tags=["history"], response_model=WeightHistoryResponse)
def get_weight_history():
    """Retrieve the weight update history of the network."""
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")

    return {
        "status": "success",
        "weight_history": mlp.get_weight_history()
    }

@app.get("/network/history/loss", tags=["history"], response_model=LossHistoryResponse)
def get_loss_history():
    """Retrieve the loss progression history of the network."""
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")

    return {
        "status": "success",
        "loss_history": mlp.get_loss_history()
    }

# ---------------------------------------------------------------------------
# Neuron & Layer manipulation
# ---------------------------------------------------------------------------

@app.post("/network/neuron/add", tags=["network"])
def add_neuron(body: AddNeuronRequest):
    """Add a neuron to the specified layer.

    :param body: AddNeuronRequest:
    :param body: AddNeuronRequest: 

    """
    mlp = get_mlp()
    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet.")

    if body.layer_index < 0 or body.layer_index >= len(mlp.layers):
        raise HTTPException(status_code=400, detail=f"layer_index must be 0..{len(mlp.layers)-1}")

    layer = mlp.layers[body.layer_index]

    # Add column to W and element to b
    new_col = np.random.randn(layer.W.shape[0], 1)
    layer.W = np.hstack([layer.W, new_col])
    layer.b = np.append(layer.b, 0.0)

    # Next layer gets an extra input row
    if body.layer_index + 1 < len(mlp.layers):
        nxt = mlp.layers[body.layer_index + 1]
        new_row = np.random.randn(1, nxt.W.shape[1])
        nxt.W = np.vstack([nxt.W, new_row])

    _log_all_weights(mlp, f"POST /network/neuron/add — layer {body.layer_index}")
    return {"status": "success", "network": mlp.to_dict()}


@app.post("/network/neuron/remove", tags=["network"])
def remove_neuron(body: RemoveNeuronRequest):
    """Remove a neuron from the specified layer.

    :param body: RemoveNeuronRequest:
    :param body: RemoveNeuronRequest: 

    """
    mlp = get_mlp()
    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet.")

    if body.layer_index < 0 or body.layer_index >= len(mlp.layers):
        raise HTTPException(status_code=400, detail=f"layer_index must be 0..{len(mlp.layers)-1}")

    layer = mlp.layers[body.layer_index]
    if layer.W.shape[1] <= 1:
        raise HTTPException(status_code=400, detail="Cannot remove last neuron in a layer.")
    if body.neuron_index < 0 or body.neuron_index >= layer.W.shape[1]:
        raise HTTPException(status_code=400, detail=f"neuron_index must be 0..{layer.W.shape[1]-1}")

    layer.W = np.delete(layer.W, body.neuron_index, axis=1)
    layer.b = np.delete(layer.b, body.neuron_index)

    # Remove corresponding input from next layer
    if body.layer_index + 1 < len(mlp.layers):
        nxt = mlp.layers[body.layer_index + 1]
        nxt.W = np.delete(nxt.W, body.neuron_index, axis=0)

    _log_all_weights(mlp, f"POST /network/neuron/remove — layer {body.layer_index}, neuron {body.neuron_index}")
    return {"status": "success", "network": mlp.to_dict()}


@app.post("/network/layer/add", tags=["network"])
def add_layer(body: AddLayerRequest):
    """Insert a new layer after the specified index.

    :param body: AddLayerRequest:
    :param body: AddLayerRequest: 

    """
    mlp = get_mlp()
    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet.")

    if body.after_layer_index < 0 or body.after_layer_index >= len(mlp.layers):
        raise HTTPException(status_code=400, detail=f"after_layer_index must be 0..{len(mlp.layers)-1}")

    act_key = body.activation.lower()
    if act_key not in ACTIVATIONS:
        raise HTTPException(status_code=400, detail=f"Unknown activation '{body.activation}'.")

    prev_n_out = mlp.layers[body.after_layer_index].W.shape[1]
    new_layer = DenseLayerVectorized(
        n_in=prev_n_out, n_out=body.n_neurons, activation=ACTIVATIONS[act_key]()
    )
    insert_idx = body.after_layer_index + 1

    # Adjust input dimension of the layer that follows
    if insert_idx < len(mlp.layers):
        nxt = mlp.layers[insert_idx]
        nxt.W = np.random.randn(body.n_neurons, nxt.W.shape[1])

    mlp.layers.insert(insert_idx, new_layer)

    _log_all_weights(mlp, f"POST /network/layer/add — after layer {body.after_layer_index}")
    return {"status": "success", "network": mlp.to_dict()}


@app.post("/network/layer/remove", tags=["network"])
def remove_layer(body: RemoveLayerRequest):
    """Remove the layer at the specified index.

    :param body: RemoveLayerRequest:
    :param body: RemoveLayerRequest: 

    """
    mlp = get_mlp()
    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet.")

    if len(mlp.layers) <= 1:
        raise HTTPException(status_code=400, detail="Cannot remove the last remaining layer.")
    if body.layer_index < 0 or body.layer_index >= len(mlp.layers):
        raise HTTPException(status_code=400, detail=f"layer_index must be 0..{len(mlp.layers)-1}")

    mlp.layers.pop(body.layer_index)

    # Fix input dimension of what is now at that position
    if body.layer_index < len(mlp.layers):
        nxt = mlp.layers[body.layer_index]
        if body.layer_index > 0:
            prev_n_out = mlp.layers[body.layer_index - 1].W.shape[1]
        else:
            prev_n_out = nxt.W.shape[0]  # keep as-is for first layer
        if nxt.W.shape[0] != prev_n_out:
            nxt.W = np.random.randn(prev_n_out, nxt.W.shape[1])

    _log_all_weights(mlp, f"POST /network/layer/remove — layer {body.layer_index}")
    return {"status": "success", "network": mlp.to_dict()}


@app.patch("/network/activation", tags=["network"])
def update_activation(body: ActivationUpdate):
    """Change the activation function of a specific layer.

    :param body: ActivationUpdate:
    :param body: ActivationUpdate: 

    """
    mlp = get_mlp()
    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet.")

    if body.layer_index < 0 or body.layer_index >= len(mlp.layers):
        raise HTTPException(status_code=400, detail=f"layer_index must be 0..{len(mlp.layers)-1}")

    act_key = body.activation.lower()
    if act_key not in ACTIVATIONS:
        raise HTTPException(status_code=400, detail=f"Unknown activation '{body.activation}'. Choose from: {list(ACTIVATIONS.keys())}")

    mlp.layers[body.layer_index].activation = ACTIVATIONS[act_key]()
    print(f"[WEIGHTS] PATCH /network/activation — layer {body.layer_index} → {act_key}")
    return {"status": "success", "network": mlp.to_dict()}

# ---------------------------------------------------------------------------
# Route principale
# ---------------------------------------------------------------------------

@app.get("/api/status")
def status():
    """ """
    return {"status": "online"}

app.mount("/", WSGIMiddleware(dash_app.server))
