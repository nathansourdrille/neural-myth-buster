import numpy as np
import pytest
from your_module import Neuron, NeuralLayer, NeuralNetwork, Activation, Loss

# --- Mocks/Concrétions pour le test ---
# On définit des versions simples pour valider la logique du réseau

class IdentityActivation(Activation):
    def forward(self, y): return y
    def backward(self, dout): return dout

class MockLoss(Loss):
    def forward(self, y, y_th, epsilon=1e-7): return np.mean((y - y_th)**2)
    def backward(self): return np.array([-1.0, 1.0]) # Gradient simulé

# --- Tests pour la classe Neuron ---

class TestNeuron:
    def test_neuron_forward(self):
        """Vérifie que la fonction forward du neurone génère les bonnes valeurs"""
        n = Neuron()
        n.activation = IdentityActivation()
        n.set_poids(np.array([0.5, -0.5]))
        n.set_bias(0.1)

        X = np.array([1.0, 2.0])
        out = n.forward(X)

        # Calcul attendu : (1*0.5 + 2*-0.5) + 0.1 = -0.4
        assert out == pytest.approx(-0.4)

    @pytest.mark.parametrize("w, resultat",
                         [(np.array([1.0, 1.0]), (2,)),
                          (np.array([1.0, 1.0, 1.0]), (3,)),
                        ])
    def test_neuron_backward_gradients(self):
        """Vérifie que le backward génère des gradients de la bonne forme."""
        n = Neuron()
        n.activation = IdentityActivation()
        n.set_poids(np.array([1.0, 1.0]))
        n.set_bias(0.0)

        n.forward(np.array([1.0, 1.0])) # Populate internal state
        dw, db = n.backward(np.array([1.0]))

        assert dw.shape == (2,)
        assert isinstance(db, float)

# --- Tests pour la classe NeuralLayer ---

class TestNeuralLayer:
    def test_add_remove_neuron(self):
        """Vérifie la gestion dynamique des neurones dans une couche."""
        layer = NeuralLayer(IdentityActivation())
        layer.add_neuron(b=0.5)
        layer.add_neuron(b=1.0)

        assert len(layer.neurons) == 2

        layer.remove_neuron(0)
        assert len(layer.neurons) == 1
        assert layer.get_neuron(0).bias == 1.0

    def test_get_neuron(self):
        """Vérifie que l'on obtient bien le bon Neurone."""
        layer = NeuralLayer()
        layer.add_neuron(b=0.5)
        layer.add_neuron(b=1.0)

        assert layer.get_neuron(1).bias == pytest.approx(0.1)


# --- Tests pour la classe NeuralNetwork ---

class TestNeuralNetwork:
    @pytest.fixture
    def basic_network(self):
        """Fixture pour créer un réseau minimal de test."""
        nn = NeuralNetwork()
        nn.loss_function = MockLoss()
        # On simule l'ajout d'une couche via une méthode concrète
        nn.add_layer(IdentityActivation())
        nn.hidden.add_neuron(b=0.0)
        return nn

    def test_network_iteration(self, basic_network):
        """Vérifie qu'une itération complète ne crash pas et remplit l'historique."""
        inputs = (np.array([1.0]), np.array([1.0])) # (X, y_th)

        initial_history_len = len(basic_network.loss_history)
        basic_network.iteration(inputs)

        assert len(basic_network.loss_history) == initial_history_len + 1
        assert basic_network.get_norm_loss() >= 0

    def test_empty_network_error(self):
        """Vérifie le comportement si on tente une itération sans couche."""
        nn = NeuralNetwork()
        with pytest.raises(AttributeError): # Ou l'erreur spécifique que tu as prévue
            nn.iteration((np.array([1]), np.array([1])))
