"""
nn_core.py — Neural network building blocks for Neural Myth Buster.

Provides activations, loss functions, dense layers, and a simple MLP class.
All operations are vectorized with NumPy for efficient batch processing.
"""

import copy
import numpy as np


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

class Sigmoid:
    """Logistic sigmoid activation: σ(x) = 1 / (1 + e^(-x))."""

    def forward(self, y: np.ndarray) -> np.ndarray:
        """Compute the forward pass for Sigmoid.
        
        :param y: Input tensor.
        :returns: Activated tensor.
        """
        self.out = 1.0 / (1.0 + np.exp(-y))
        return self.out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Compute the backward pass for Sigmoid.
        
        :param dout: Gradient of the loss with respect to the output.
        :returns: Gradient of the loss with respect to the input.
        """
        return dout * self.out * (1.0 - self.out)


class ReLU:
    """Rectified Linear Unit: max(0, x)."""

    def forward(self, y: np.ndarray) -> np.ndarray:
        """Compute the forward pass for ReLU.
        
        :param y: Input tensor.
        :returns: Activated tensor.
        """
        self.mask = y > 0
        return y * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Compute the backward pass for ReLU.
        
        :param dout: Gradient of the loss with respect to the output.
        :returns: Gradient of the loss with respect to the input.
        """
        return dout * self.mask

class TanH:
    """Hyperbolic tangent activation: tanh(x) = (e^x - e^(-x))/(e^x + e^(-x))"""

    def forward(self, y:np.array) -> np.array:
        self.out = (np.exp(y) - np.exp(-y))/(np.exp(y) + np.exp(-y))
        return self.out

    def backward(self, dout:np.array) -> np.array:
        return 1 - self.out**2

# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

class BinaryCrossEntropy:
    """Binary Cross-Entropy loss.
    
    NOTE — When the final layer uses Sigmoid activation, the combined gradient
    simplifies to (y_pred - y_true) / N, which is numerically more stable.
    The explicit form below is kept for generality and educational clarity.
    For production, consider a fused SigmoidCrossEntropy layer.


    """

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
        """Compute the Binary Cross-Entropy loss.

        :param y_pred: Predicted probabilities.
        :param y_true: Ground truth labels.
        :param eps: Epsilon value to prevent log(0).
        :returns: Computed scalar loss.
        """
        self.y_true = y_true
        self.y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = self.y_true * np.log(self.y_pred) + (1 - self.y_true) * np.log(1 - self.y_pred)
        return -float(np.mean(loss))

    def backward(self) -> np.ndarray:
        """Compute the gradient of the loss with respect to the predictions.
        
        :returns: Gradient of the loss.
        """
        N = self.y_true.shape[0]
        return (self.y_pred - self.y_true) / (self.y_pred * (1 - self.y_pred)) / N

class MeanSquaredError:
    """
    Mean squared error loss.
    """
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, eps:float = 1e-12)-> float:
        self.y_true = y_true
        self.y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = (y_true-y_pred)**2
        return 1/y_pred.size*np.sum(loss)

    def backward(self) -> np.ndarray:
        return 2 * (self.y_true - self.y_pred)

# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class DenseLayerVectorized:
    """Fully-connected (dense) layer with a pluggable activation."""

    def __init__(self, n_in: int, n_out: int, activation, scale: float | None = None):
        """Initialize the DenseLayerVectorized.

        :param n_in: Number of input features.
        :param n_out: Number of output neurons.
        :param activation: Activation function instance.
        :param scale: Weight initialization scale.
        """
        if scale is None:
            # Xavier / Glorot init — keeps activations in a healthy range
            scale = np.sqrt(2.0 / (n_in + n_out))
        self.W = np.random.randn(n_in, n_out) * scale
        self.b = np.zeros((n_out,), dtype=float)
        self.activation = activation

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Perform the forward pass.

        :param X: Input data matrix.
        :returns: Activated outputs.
        """
        self.X = X
        self.y = X @ self.W + self.b
        return self.activation.forward(self.y)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Perform the backward pass.

        :param dout: Upstream gradients.
        :returns: Gradients to pass to the previous layer.
        """
        dy = self.activation.backward(dout)
        self.dW = self.X.T @ dy
        self.db = np.sum(dy, axis=0)
        return dy @ self.W.T

    def step(self, lr: float) -> None:
        """Update weights and biases using the computed gradients.

        :param lr: Learning rate.
        """
        self.W -= lr * self.dW
        self.b -= lr * self.db

    def to_dict(self) -> dict:
        """Serialize layer state for the API / frontend."""
        has_grads = (
            hasattr(self, 'dW') and self.dW is not None
            and hasattr(self, 'db') and self.db is not None
            and self.dW.shape == self.W.shape
            and self.db.shape == self.b.shape
        )
        return {
            "activation": self.activation.__class__.__name__,
            "neurons": [{"id" : i,
                         "weights": [w for w in self.W[:, i]],
                         "biase": self.b[i],
                         "gradient": {
                             "dW": [round(float(self.dW[j, i]), 6) for j in range(self.dW.shape[0])],
                             "db": round(float(self.db[i]), 6),
                         } if has_grads else None
                         } for i in range(len(self.b))]
        }


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class MultiLayerPerceptron:
    """Simple sequential MLP built from a list of DenseLayerVectorized."""

    def __init__(self, layers: list[DenseLayerVectorized]):
        """Initialize the MultiLayerPerceptron.

        :param layers: List of DenseLayerVectorized instances.
        """
        self.layers = layers
        self.loss_history: list[float] = []
        self.weight_history: list[dict] = []

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Perform a forward pass through all layers.

        :param X: Input data matrix.
        :returns: Final predictions.
        """
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dLoss: np.ndarray) -> np.ndarray:
        """Perform a backward pass through all layers.

        :param dLoss: Gradients of the loss with respect to the final layer's output.
        :returns: Gradients of the loss with respect to the network's input.
        """
        for layer in reversed(self.layers):
            dLoss = layer.backward(dLoss)
        return dLoss

    def step(self, lr: float) -> None:
        """Update weights and biases for all layers.

        :param lr: Learning rate.
        """
        for layer in self.layers:
            layer.step(lr)

    def _snapshot_weights(self) -> dict:
        """Deep-copy current weights and biases for history tracking."""
        return {
            "layers": [
                {"weights": layer.W.copy().tolist(), "biases": layer.b.copy().tolist()}
                for layer in self.layers
            ]
        }


    def get_loss_history(self) -> list[float]:
        """Retrieve the recorded loss history.

        :returns: List of recorded scalar loss values.
        """
        return self.loss_history

    def get_weight_history(self) -> list[dict]:
        """Retrieve the recorded weight history.

        :returns: List of weight snapshots.
        """
        return self.weight_history

    def to_dict(self) -> dict:
        """Serialize the network state for the API/frontend.

        :returns: Dictionary containing all layers' weights, biases, and gradients.
        """
        return {"layers": [
                    {
                        "id" : i,
                        "neurons" : self.layers[i].to_dict()["neurons"],
                        "activation" : self.layers[i].to_dict()["activation"]
                    }
                for i in range(len(self.layers))]
            }
