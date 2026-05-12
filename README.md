# NeuralMythBuster 

**NeuralMythBuster** is an interactive educational tool designed to explore and understand the inner workings of Multilayer Perceptrons (MLPs). Through an interactive interface, users can manipulate weights, observe gradients, and visualize the decision boundary of a neural network in real-time.

## Features

- **Dynamic Visualization**: Graphical representation of the network with highlighting of selected neurons.
- **Direct Manipulation**: Modification of weights and biases via the interface, with immediate updating of the loss.
- **Gradient Display**: Coloration of connections based on gradients to understand how the network "learns".
- **Multi-Datasets**: Test the network on different datasets (Moons, Blobs, California Housing).
- **Weight History**: Visualize the evolution of weight matrices over iterations.
- **Desktop & Web Interface**: Available as a Dash web application.

## Installation and Launch

### Launch with Docker (Recommended)

The easiest way to launch NeuralMythBuster is using Docker Compose:

```bash
sudo docker compose up -d --build
```

- **Web Interface**: [http://localhost:8050](http://localhost:8050)

### Detailed Guide

For more information on usage and launching (including without Docker), please refer to the file: **[INSTRUCTIONS.md](./INSTRUCTIONS.md)**

## Project Structure

- `src/interface/`: Source code for the frontend part (Dash & CustomTkinter).
- `src/backend/`: Source code for the compute engine (FastAPI & Core NN).
- `src/nn_core.py`: "From scratch" implementation of the neural network.

## Documentation

The project is fully documented with Python docstrings and explanatory comments to facilitate understanding and contribution.
