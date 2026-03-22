"""
state_manager.py - Manager of the shared MultiLayerPerceptron instance between
the backend and the dash interface.
"""

from src.backend.nn_core import MultiLayerPerceptron
import requests

mlp_instance: MultiLayerPerceptron | None = None

def get_mlp():
    if mlp_instance == None:
        res = requests.post("http://127.0.0.1:8000/network",
                    json={
                        "layers" : [{"n_in": 2,
                                     "n_out": 4,
                                     "activation": "sigmoid"}]
                    })
        print(res)
    return mlp_instance

def set_mlp(new_mlp):
    global mlp_instance
    mlp_instance = new_mlp