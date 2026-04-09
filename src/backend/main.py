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
from src.backend.state_manager import set_mlp, get_mlp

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

class TrainRequest(BaseModel):
    """Body for POST /network/train."""
    X: list[list[float]]
    y: list[list[float]]
    epochs: int = 1
    lr: float = 0.01
    loss: str = "bce"  # key in LOSS_FUNCTIONS

class PredictRequest(BaseModel):
    """Body for POST /network/predict."""
    X: list[list[float]]

# --- Response Models ---
class NetworkResponse(BaseModel):
    status: str
    network: dict[str, Any]

class LayerUpdateResponse(BaseModel):
    status: str
    updated_layer: dict[str, Any]

class TrainResponse(BaseModel):
    status: str
    epochs: int
    final_loss: float
    loss_history: list[float]

class PredictResponse(BaseModel):
    status: str
    predictions: list[list[float]]

class WeightHistoryResponse(BaseModel):
    status: str
    weight_history: list[Any]

class LossHistoryResponse(BaseModel):
    status: str
    loss_history: list[float]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# @app.get("/", tags=["health"])
# def health_check():
#     """Simple health-check / root endpoint."""
#     return {"status": "ok", "service": "neural-myth-buster"}


@app.post("/network", tags=["network"], response_model=NetworkResponse)
def create_network(body: NetworkCreate):
    """
    Create a new MLP from the given layer specifications.

    Example body:
        {"layers": [{"n_in": 2, "n_out": 4, "activation": "relu"},
                     {"n_in": 4, "n_out": 1, "activation": "sigmoid"}]}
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
    return {
        "status": "success",
        "network": mlp.to_dict()
    }


# @app.get("/network", tags=["network"], response_model=NetworkResponse)
# def get_network():
#     """Return the current MLP architecture with its weights."""
#     mlp = get_mlp()

#     if mlp is None:
#         raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")
#     return {
#         "status": "success",
#         "network": mlp.to_dict(),
#     }


@app.patch("/network/weights", tags=["network"], response_model=LayerUpdateResponse)
def update_weights(body: WeightUpdate):
    """
    Update the weights and/or biases of a specific layer.

    Send a JSON body with:
        - layer_index: int  (0-based)
        - weights: [[...], ...]  (optional, shape must match)
        - biases: [...]          (optional, shape must match)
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

    return {
        "status": "success",
        "updated_layer": layer.to_dict(),
    }


# ---------------------------------------------------------------------------
# Training & Prediction Routes
# ---------------------------------------------------------------------------

@app.post("/network/train", tags=["training"], response_model=TrainResponse)
def train_network(body: TrainRequest):
    """
    Train the network for N epochs.

    Example body:
        {"X": [[0,0],[0,1],[1,0],[1,1]], "y": [[0],[1],[1],[0]],
         "epochs": 100, "lr": 0.1, "loss": "bce"}
    """
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")

    loss_key = body.loss.lower()
    if loss_key not in LOSS_FUNCTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown loss '{body.loss}'. Choose from: {list(LOSS_FUNCTIONS.keys())}",
        )

    X = np.array(body.X)
    y = np.array(body.y)
    loss_fn = LOSS_FUNCTIONS[loss_key]()

    losses = mlp.train(X, y, loss_fn=loss_fn, lr=body.lr, epochs=body.epochs)

    return {
        "status": "success",
        "epochs": body.epochs,
        "final_loss": losses[-1],
        "loss_history": losses,
    }


@app.post("/network/predict", tags=["training"], response_model=PredictResponse)
def predict(body: PredictRequest):
    """
    Run a forward pass (inference) on the current network.

    Example body:
        {"X": [[0, 1], [1, 0]]}
    """
    print(body)
    mlp = get_mlp()

    if mlp is None:
        raise HTTPException(status_code=404, detail="No network created yet. POST /network first.")

    X = np.array(body.X)
    output = mlp.predict(X)

    return {
        "status": "success",
        "predictions": output.tolist(),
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
# Route principale
# ---------------------------------------------------------------------------

@app.get("/api/status")
def status():
    return {"status": "online"}

app.mount("/", WSGIMiddleware(dash_app.server))
