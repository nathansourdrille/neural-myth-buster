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
        """

        :param y: np.ndarray:
        :param y: np.ndarray: 

        """
        self.out = 1.0 / (1.0 + np.exp(-y))
        return self.out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """

        :param dout: np.ndarray:
        :param dout: np.ndarray: 

        """
        return dout * self.out * (1.0 - self.out)


class ReLU:
    """Rectified Linear Unit: max(0, x)."""

    def forward(self, y: np.ndarray) -> np.ndarray:
        """

        :param y: np.ndarray:
        :param y: np.ndarray: 

        """
        self.mask = y > 0
        return y * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """

        :param dout: np.ndarray:
        :param dout: np.ndarray: 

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
        """

        :param y_pred: np.ndarray:
        :param y_true: np.ndarray:
        :param eps: float:  (Default value = 1e-12)
        :param y_pred: np.ndarray: 
        :param y_true: np.ndarray: 
        :param eps: float:  (Default value = 1e-12)

        """
        self.y_true = y_true
        self.y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = self.y_true * np.log(self.y_pred) + (1 - self.y_true) * np.log(1 - self.y_pred)
        return -float(np.mean(loss))

    def backward(self) -> np.ndarray:
        """ """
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
        """

        :param n_in: int:
        :param n_out: int:
        :param activation: param scale: float | None:  (Default value = None)
        :param n_in: int: 
        :param n_out: int: 
        :param scale: float | None:  (Default value = None)

        """
        if scale is None:
            # Xavier / Glorot init — keeps activations in a healthy range
            scale = np.sqrt(2.0 / (n_in + n_out))
        self.W = np.random.randn(n_in, n_out) * scale
        self.b = np.zeros((n_out,), dtype=float)
        self.activation = activation

    def forward(self, X: np.ndarray) -> np.ndarray:
        """

        :param X: np.ndarray:
        :param X: np.ndarray: 

        """
        self.X = X
        self.y = X @ self.W + self.b
        return self.activation.forward(self.y)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """

        :param dout: np.ndarray:
        :param dout: np.ndarray: 

        """
        dy = self.activation.backward(dout)
        self.dW = self.X.T @ dy
        self.db = np.sum(dy, axis=0)
        return dy @ self.W.T

    def step(self, lr: float) -> None:
        """

        :param lr: float:
        :param lr: float: 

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
        """

        :param layers: list[DenseLayerVectorized]:
        :param layers: list[DenseLayerVectorized]: 

        """
        self.layers = layers
        self.loss_history: list[float] = []
        self.weight_history: list[dict] = []

    def forward(self, X: np.ndarray) -> np.ndarray:
        """

        :param X: np.ndarray:
        :param X: np.ndarray: 

        """
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dLoss: np.ndarray) -> np.ndarray:
        """

        :param dLoss: np.ndarray:
        :param dLoss: np.ndarray: 

        """
        for layer in reversed(self.layers):
            dLoss = layer.backward(dLoss)
        return dLoss

    def step(self, lr: float) -> None:
        """

        :param lr: float:
        :param lr: float: 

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

    def train_step(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        loss_fn,
        lr: float = 0.01,
    ) -> float:
        """Execute one full training iteration:
            forward → compute loss → backward → update weights.
        
        Records the loss value and a snapshot of all weights into
        ``loss_history`` and ``weight_history`` respectively.
        
        Returns the scalar loss for this step.

        :param X: np.ndarray:
        :param y_true: np.ndarray:
        :param loss_fn: param lr: float:  (Default value = 0.01)
        :param X: np.ndarray: 
        :param y_true: np.ndarray: 
        :param lr: float:  (Default value = 0.01)

        """
        y_pred = self.forward(X)
        loss = loss_fn.forward(y_pred, y_true)
        dLoss = loss_fn.backward()
        self.backward(dLoss)
        self.step(lr)

        self.loss_history.append(loss)
        self.weight_history.append(self._snapshot_weights())

        return loss

    def train(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        loss_fn,
        lr: float = 0.01,
        epochs: int = 1,
    ) -> list[float]:
        """Train the network for *epochs* iterations.
        
        Returns the list of loss values recorded during this call
        (one per epoch).

        :param X: np.ndarray:
        :param y_true: np.ndarray:
        :param loss_fn: param lr: float:  (Default value = 0.01)
        :param epochs: int:  (Default value = 1)
        :param X: np.ndarray: 
        :param y_true: np.ndarray: 
        :param lr: float:  (Default value = 0.01)
        :param epochs: int:  (Default value = 1)

        """
        losses: list[float] = []
        for _ in range(epochs):
            loss = self.train_step(X, y_true, loss_fn=loss_fn, lr=lr)
            losses.append(loss)
        return losses

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run a forward pass and return the output (alias for inference).

        :param X: np.ndarray:
        :param X: np.ndarray: 

        """
        return self.forward(X)

    def get_loss_history(self) -> list[float]:
        """ """
        return self.loss_history

    def get_weight_history(self) -> list[dict]:
        """ """
        return self.weight_history

    def to_dict(self) -> dict:
        """ """
        return {"layers": [
                    {
                        "id" : i,
                        "neurons" : self.layers[i].to_dict()["neurons"],
                        "activation" : self.layers[i].to_dict()["activation"]
                    }
                for i in range(len(self.layers))]
            }
