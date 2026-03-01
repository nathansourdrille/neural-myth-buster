"""Quick test script — start the server first, then run this.
python -m poetry run uvicorn src.backend.main:app --reload
python -m poetry run python test_network.py

"""


import urllib.request
import json

resp = urllib.request.urlopen("http://127.0.0.1:8000/network")
data = json.loads(resp.read().decode())

network = data["network"]
print("=" * 50)
print("  Neural Myth Buster -- Network Summary")
print("=" * 50)

for i, layer in enumerate(network["layers"]):
    weights = layer["weights"]
    biases = layer["biases"]
    n_in = len(weights)
    n_out = len(weights[0])

    print(f"\n  Layer {i + 1}: {n_in} -> {n_out}  |  Activation: {layer['activation']}")
    print(f"   Weights shape: ({n_in}, {n_out})")
    print(f"   Biases shape:  ({len(biases)},)")
    print(f"   Weight sample (row 0): {[round(w, 4) for w in weights[0]]}")
    print(f"   Biases:                {[round(b, 4) for b in biases]}")

print("\n" + "=" * 50)
print(f"  Total layers: {len(network['layers'])}")
print("=" * 50)
