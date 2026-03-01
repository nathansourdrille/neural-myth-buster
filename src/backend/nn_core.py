"""
nn_core.py — Neural network building blocks for Neural Myth Buster.

Provides activations, loss functions, dense layers, and a simple MLP class.
All operations are vectorized with NumPy for efficient batch processing.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

class Sigmoid:
    """Logistic sigmoid activation: σ(x) = 1 / (1 + e^(-x))."""

    def forward(self, y: np.ndarray) -> np.ndarray:
        self.out = 1.0 / (1.0 + np.exp(-y))
        return self.out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.out * (1.0 - self.out)


class ReLU:
    """Rectified Linear Unit: max(0, x)."""

    def forward(self, y: np.ndarray) -> np.ndarray:
        self.mask = y > 0
        return y * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

class BinaryCrossEntropy:
    """
    Binary Cross-Entropy loss.

    NOTE — When the final layer uses Sigmoid activation, the combined gradient
    simplifies to (y_pred - y_true) / N, which is numerically more stable.
    The explicit form below is kept for generality and educational clarity.
    For production, consider a fused SigmoidCrossEntropy layer.
    """

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
        self.y_true = y_true
        self.y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = self.y_true * np.log(self.y_pred) + (1 - self.y_true) * np.log(1 - self.y_pred)
        return -float(np.mean(loss))

    def backward(self) -> np.ndarray:
        N = self.y_true.shape[0]
        return (self.y_pred - self.y_true) / (self.y_pred * (1 - self.y_pred)) / N


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class DenseLayerVectorized:
    """
    Fully-connected (dense) layer with a pluggable activation.

    Parameters
    ----------
    n_in : int   — number of input features
    n_out : int  — number of output neurons
    activation   — activation object with forward() / backward()
    scale : float — weight initialisation scale (default 1.0 for UI visibility;
                    use ~0.01 or He/Xavier init for real training)
    """

    def __init__(self, n_in: int, n_out: int, activation, scale: float = 1.0):
        self.W = np.random.randn(n_in, n_out) * scale
        self.b = np.zeros((n_out,), dtype=float)
        self.activation = activation

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X = X
        self.y = X @ self.W + self.b
        return self.activation.forward(self.y)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dy = self.activation.backward(dout)
        self.dW = self.X.T @ dy
        self.db = np.sum(dy, axis=0)
        return dy @ self.W.T

    def step(self, lr: float) -> None:
        self.W -= lr * self.dW
        self.b -= lr * self.db

    def to_dict(self) -> dict:
        """Serialize layer state for the API / frontend."""
        return {
            "activation": self.activation.__class__.__name__,
            "weights": self.W.tolist(),
            "biases": self.b.tolist(),
        }


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class MultiLayerPerceptron:
    """Simple sequential MLP built from a list of DenseLayerVectorized."""

    def __init__(self, layers: list[DenseLayerVectorized]):
        self.layers = layers

    def forward(self, X: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dLoss: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            dLoss = layer.backward(dLoss)
        return dLoss

    def step(self, lr: float) -> None:
        for layer in self.layers:
            layer.step(lr)

    def to_dict(self) -> dict:
        return {"layers": [layer.to_dict() for layer in self.layers]}
