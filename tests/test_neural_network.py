"""
test_neural_network.py — Comprehensive unit tests for src.backend.nn_core.

Covers every public class:
    Sigmoid, ReLU, BinaryCrossEntropy, DenseLayerVectorized, MultiLayerPerceptron.
"""

import numpy as np
import pytest

from src.backend.nn_core import (
    BinaryCrossEntropy,
    DenseLayerVectorized,
    MultiLayerPerceptron,
    ReLU,
    Sigmoid,
)


# ======================================================================
#  Sigmoid
# ======================================================================


class TestSigmoid:
    """Tests for the Sigmoid activation."""

    def test_forward_output_range(self):
        """All outputs should lie in (0, 1)."""
        sig = Sigmoid()
        x = np.linspace(-10, 10, 100).reshape(1, -1)
        out = sig.forward(x)
        assert np.all(out > 0) and np.all(out < 1)

    def test_forward_at_zero(self):
        """σ(0) = 0.5 exactly."""
        sig = Sigmoid()
        out = sig.forward(np.array([[0.0]]))
        assert out == pytest.approx(0.5)

    def test_forward_symmetry(self):
        """σ(-x) = 1 - σ(x)."""
        sig = Sigmoid()
        x = np.array([[1.5, -1.5]])
        out = sig.forward(x)
        assert out[0, 0] == pytest.approx(1.0 - out[0, 1])

    def test_backward_shape(self):
        """Gradient shape must match the input shape."""
        sig = Sigmoid()
        x = np.random.randn(3, 4)
        sig.forward(x)
        grad = sig.backward(np.ones_like(x))
        assert grad.shape == x.shape

    def test_backward_at_zero(self):
        """σ'(0) = σ(0)·(1 - σ(0)) = 0.25."""
        sig = Sigmoid()
        sig.forward(np.array([[0.0]]))
        grad = sig.backward(np.array([[1.0]]))
        assert grad[0, 0] == pytest.approx(0.25)


# ======================================================================
#  ReLU
# ======================================================================


class TestReLU:
    """Tests for the ReLU activation."""

    def test_forward_positive_passthrough(self):
        """Positive values pass through unchanged."""
        relu = ReLU()
        x = np.array([[1.0, 2.0, 3.0]])
        out = relu.forward(x)
        np.testing.assert_array_equal(out, x)

    def test_forward_negative_zeroed(self):
        """Negative values are zeroed out."""
        relu = ReLU()
        x = np.array([[-1.0, -5.0, -0.01]])
        out = relu.forward(x)
        np.testing.assert_array_equal(out, np.zeros_like(x))

    def test_forward_zero_input(self):
        """Zero maps to zero (not strictly positive)."""
        relu = ReLU()
        out = relu.forward(np.array([[0.0]]))
        assert out[0, 0] == 0.0

    def test_backward_gradient_mask(self):
        """Gradient flows only through positions that were > 0 in forward."""
        relu = ReLU()
        x = np.array([[3.0, -2.0, 0.5, -0.1]])
        relu.forward(x)
        grad = relu.backward(np.ones_like(x))
        expected = np.array([[1.0, 0.0, 1.0, 0.0]])
        np.testing.assert_array_equal(grad, expected)

    def test_backward_shape(self):
        """Gradient shape must match the input shape."""
        relu = ReLU()
        x = np.random.randn(5, 3)
        relu.forward(x)
        grad = relu.backward(np.ones_like(x))
        assert grad.shape == x.shape


# ======================================================================
#  BinaryCrossEntropy
# ======================================================================


class TestBinaryCrossEntropy:
    """Tests for the BCE loss function."""

    def test_perfect_prediction_low_loss(self):
        """Loss should be near zero when predictions are perfect."""
        bce = BinaryCrossEntropy()
        y_true = np.array([1.0, 0.0, 1.0])
        y_pred = np.array([0.999, 0.001, 0.999])
        loss = bce.forward(y_pred, y_true)
        assert loss == pytest.approx(0.0, abs=0.01)

    def test_worst_prediction_high_loss(self):
        """Loss should be high when predictions are inverted."""
        bce = BinaryCrossEntropy()
        y_true = np.array([1.0, 0.0])
        y_pred = np.array([0.01, 0.99])
        loss = bce.forward(y_pred, y_true)
        assert loss > 2.0  # -ln(0.01) ≈ 4.6

    def test_no_nan_with_extreme_predictions(self):
        """Clipping should prevent NaN/Inf even with 0.0 or 1.0 predictions."""
        bce = BinaryCrossEntropy()
        y_true = np.array([1.0, 0.0])
        y_pred = np.array([0.0, 1.0])  # would be log(0) without clipping
        loss = bce.forward(y_pred, y_true)
        assert np.isfinite(loss)

    def test_backward_shape(self):
        """Gradient shape must match the prediction shape."""
        bce = BinaryCrossEntropy()
        y_true = np.array([1.0, 0.0, 1.0])
        y_pred = np.array([0.7, 0.3, 0.8])
        bce.forward(y_pred, y_true)
        grad = bce.backward()
        assert grad.shape == y_pred.shape

    def test_backward_no_nan(self):
        """Gradients should be finite for normal predictions."""
        bce = BinaryCrossEntropy()
        y_true = np.array([1.0, 0.0])
        y_pred = np.array([0.6, 0.4])
        bce.forward(y_pred, y_true)
        grad = bce.backward()
        assert np.all(np.isfinite(grad))


# ======================================================================
#  DenseLayerVectorized
# ======================================================================


class TestDenseLayerVectorized:
    """Tests for the dense (fully-connected) layer."""

    def test_forward_output_shape_single(self):
        """Single sample: (1, n_in) → (1, n_out)."""
        layer = DenseLayerVectorized(n_in=3, n_out=2, activation=ReLU())
        X = np.random.randn(1, 3)
        out = layer.forward(X)
        assert out.shape == (1, 2)

    def test_forward_output_shape_batch(self):
        """Batch of samples: (B, n_in) → (B, n_out)."""
        layer = DenseLayerVectorized(n_in=4, n_out=5, activation=Sigmoid())
        X = np.random.randn(8, 4)
        out = layer.forward(X)
        assert out.shape == (8, 5)

    def test_backward_gradient_shapes(self):
        """dW, db, and returned gradient must have correct shapes."""
        layer = DenseLayerVectorized(n_in=3, n_out=2, activation=ReLU())
        X = np.random.randn(4, 3)
        layer.forward(X)
        dout = np.ones((4, 2))
        dX = layer.backward(dout)

        assert layer.dW.shape == (3, 2)   # same as W
        assert layer.db.shape == (2,)     # same as b
        assert dX.shape == (4, 3)         # same as input X

    def test_step_updates_weights(self):
        """After step(), weights and biases should be different."""
        layer = DenseLayerVectorized(n_in=2, n_out=2, activation=ReLU())
        X = np.random.randn(1, 2)
        layer.forward(X)
        layer.backward(np.ones((1, 2)))

        W_before = layer.W.copy()
        b_before = layer.b.copy()
        layer.step(lr=0.1)

        assert not np.array_equal(W_before, layer.W)
        # bias may stay 0 if db is 0 for some configs, but generally changes
        # We check at least one of them changed:
        assert not np.array_equal(W_before, layer.W) or not np.array_equal(b_before, layer.b)

    def test_to_dict_structure(self):
        """to_dict() must contain 'activation', 'weights', 'biases' keys."""
        layer = DenseLayerVectorized(n_in=3, n_out=2, activation=Sigmoid())
        d = layer.to_dict()
        assert set(d.keys()) == {"activation", "neurons"}
        assert d["activation"] == "Sigmoid"
        assert set(d["neurons"][0].keys()) == {"id", "weights", "biase", "gradient"}
        assert len(d["neurons"]) == 2  # n_out
        n = d["neurons"][0]
        assert len(n["weights"]) == 3     # n_in rows
        assert n["biase"] == 0.0      # n_out
        assert n["gradient"] == None

    def test_custom_scale(self):
        """Weights with scale=0.01 should be much smaller than scale=1.0."""
        np.random.seed(42)
        layer_small = DenseLayerVectorized(n_in=10, n_out=10, activation=ReLU(), scale=0.01)
        np.random.seed(42)
        layer_big = DenseLayerVectorized(n_in=10, n_out=10, activation=ReLU(), scale=1.0)
        assert np.max(np.abs(layer_small.W)) < np.max(np.abs(layer_big.W))


# ======================================================================
#  MultiLayerPerceptron
# ======================================================================


class TestMultiLayerPerceptron:
    """Tests for the MLP (full network)."""

    @pytest.fixture
    def simple_mlp(self):
        """A small 2→4→1 network for testing."""
        np.random.seed(0)
        return MultiLayerPerceptron([
            DenseLayerVectorized(n_in=2, n_out=4, activation=ReLU()),
            DenseLayerVectorized(n_in=4, n_out=1, activation=Sigmoid()),
        ])

    def test_forward_output_shape(self, simple_mlp):
        """Forward pass should produce the correct output shape."""
        X = np.random.randn(5, 2)
        out = simple_mlp.forward(X)
        assert out.shape == (5, 1)

    def test_forward_output_range_with_sigmoid(self, simple_mlp):
        """With Sigmoid output, values must be in (0, 1)."""
        X = np.random.randn(10, 2)
        out = simple_mlp.forward(X)
        assert np.all(out > 0) and np.all(out < 1)

    def test_forward_backward_no_crash(self, simple_mlp):
        """A full forward → backward cycle should run without errors."""
        X = np.random.randn(3, 2)
        out = simple_mlp.forward(X)
        dLoss = np.ones_like(out)
        simple_mlp.backward(dLoss)
        simple_mlp.step(lr=0.01)
        # No assertion — test passes if nothing raises.

    def test_to_dict_structure(self, simple_mlp):
        """to_dict() should return a dict with a 'layers' list."""
        d = simple_mlp.to_dict()
        assert "layers" in d
        assert len(d["layers"]) == 2
        for layer_d in d["layers"]:
            assert "activation" in layer_d
            assert "neurons" in layer_d

    def test_train_step_records_loss(self, simple_mlp):
        """train_step should append one value to loss_history."""
        bce = BinaryCrossEntropy()
        X = np.array([[0.0, 0.0], [1.0, 1.0]])
        y = np.array([[0.0], [1.0]])

        assert len(simple_mlp.loss_history) == 0
        loss = simple_mlp.train_step(X, y, loss_fn=bce, lr=0.01)
        assert len(simple_mlp.loss_history) == 1
        assert simple_mlp.loss_history[0] == pytest.approx(loss)

    def test_train_step_records_weight_history(self, simple_mlp):
        """train_step should append one snapshot to weight_history."""
        bce = BinaryCrossEntropy()
        X = np.array([[1.0, 0.0]])
        y = np.array([[1.0]])

        assert len(simple_mlp.weight_history) == 0
        simple_mlp.train_step(X, y, loss_fn=bce, lr=0.01)
        assert len(simple_mlp.weight_history) == 1

        snapshot = simple_mlp.weight_history[0]
        assert "layers" in snapshot
        assert len(snapshot["layers"]) == 2

    def test_multiple_train_steps_accumulate_history(self, simple_mlp):
        """Running N train_steps should produce N entries in both histories."""
        bce = BinaryCrossEntropy()
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        y = np.array([[1.0], [1.0]])

        n_steps = 5
        for _ in range(n_steps):
            simple_mlp.train_step(X, y, loss_fn=bce, lr=0.01)

        assert len(simple_mlp.get_loss_history()) == n_steps
        assert len(simple_mlp.get_weight_history()) == n_steps

    def test_training_reduces_loss(self):
        """Over many steps on a simple problem, loss should decrease."""
        np.random.seed(42)
        mlp = MultiLayerPerceptron([
            DenseLayerVectorized(n_in=2, n_out=8, activation=ReLU(), scale=0.5),
            DenseLayerVectorized(n_in=8, n_out=1, activation=Sigmoid(), scale=0.5),
        ])
        bce = BinaryCrossEntropy()

        # Simple linearly separable data
        X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = np.array([[0.0], [1.0], [1.0], [0.0]])  # XOR

        # Train for several iterations
        for _ in range(200):
            mlp.train_step(X, y, loss_fn=bce, lr=0.1)

        history = mlp.get_loss_history()
        # Loss at end should be lower than loss at start (on average)
        avg_first_5 = np.mean(history[:5])
        avg_last_5 = np.mean(history[-5:])
        assert avg_last_5 < avg_first_5

    def test_empty_histories_on_init(self, simple_mlp):
        """Fresh network should have empty history lists."""
        assert simple_mlp.get_loss_history() == []
        assert simple_mlp.get_weight_history() == []

    # ------------------------------------------------------------------
    #  predict()
    # ------------------------------------------------------------------

    def test_predict_output_shape(self, simple_mlp):
        """predict() should return the same shape as forward()."""
        X = np.array([[1.0, 0.5], [0.2, 0.8]])
        out = simple_mlp.predict(X)
        assert out.shape == (2, 1)

    def test_predict_output_range_sigmoid(self, simple_mlp):
        """With Sigmoid final layer, predict() values must be in (0, 1)."""
        X = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 2.0]])
        out = simple_mlp.predict(X)
        assert np.all(out > 0) and np.all(out < 1)

    def test_predict_matches_forward(self, simple_mlp):
        """predict() and forward() must return identical results."""
        np.random.seed(99)
        X = np.random.randn(4, 2)
        np.testing.assert_array_equal(simple_mlp.predict(X), simple_mlp.forward(X))

    # ------------------------------------------------------------------
    #  train()
    # ------------------------------------------------------------------

    def test_train_single_epoch(self, simple_mlp):
        """train(epochs=1) should behave like one train_step."""
        bce = BinaryCrossEntropy()
        X = np.array([[1.0, 0.0]])
        y = np.array([[1.0]])

        losses = simple_mlp.train(X, y, loss_fn=bce, lr=0.01, epochs=1)
        assert len(losses) == 1
        assert len(simple_mlp.get_loss_history()) == 1

    def test_train_multiple_epochs_returns_correct_count(self, simple_mlp):
        """train(epochs=10) should return exactly 10 loss values."""
        bce = BinaryCrossEntropy()
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        y = np.array([[1.0], [0.0]])

        losses = simple_mlp.train(X, y, loss_fn=bce, lr=0.01, epochs=10)
        assert len(losses) == 10
        assert len(simple_mlp.get_loss_history()) == 10
        assert len(simple_mlp.get_weight_history()) == 10

    def test_train_reduces_loss_simple_vector(self):
        """Training on a trivial 1-sample problem should reduce loss."""
        np.random.seed(7)
        mlp = MultiLayerPerceptron([
            DenseLayerVectorized(n_in=2, n_out=4, activation=ReLU(), scale=0.5),
            DenseLayerVectorized(n_in=4, n_out=1, activation=Sigmoid(), scale=0.5),
        ])
        bce = BinaryCrossEntropy()

        X = np.array([[1.0, 0.0]])
        y = np.array([[1.0]])

        losses = mlp.train(X, y, loss_fn=bce, lr=0.1, epochs=50)
        assert losses[-1] < losses[0]
