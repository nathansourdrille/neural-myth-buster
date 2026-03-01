"""
main.py — FastAPI entrypoint for Neural Myth Buster.

Run locally with:
    uvicorn src.backend.main:app --reload
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.backend.nn_core import (
    DenseLayerVectorized,
    MultiLayerPerceptron,
    ReLU,
    Sigmoid,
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
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["health"])
def health_check():
    """Simple health-check / root endpoint."""
    return {"status": "ok", "service": "neural-myth-buster"}


@app.get("/network", tags=["network"])
def get_network():
    """
    Initialise a simple Multi-Layer Perceptron (e.g. for the XOR problem)
    and return its architecture with initial random weights.

    NOTE: A new MLP with fresh random weights is created on every call.
    State persistence will be added in a later iteration.
    """
    mlp = MultiLayerPerceptron([
        DenseLayerVectorized(n_in=2, n_out=4, activation=ReLU()),
        DenseLayerVectorized(n_in=4, n_out=1, activation=Sigmoid()),
    ])

    return {
        "status": "success",
        "network": mlp.to_dict(),
    }
