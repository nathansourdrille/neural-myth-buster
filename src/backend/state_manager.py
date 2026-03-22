"""
state_manager.py - Manager of the shared MultiLayerPerceptron instance between
the backend and the dash interface.
"""

from src.backend.nn_core import MultiLayerPerceptron


mlp_instance: MultiLayerPerceptron | None = None

def get_mlp():
    return mlp_instance

def set_mlp(new_mlp):
    global mlp_instance
    mlp_instance = new_mlp