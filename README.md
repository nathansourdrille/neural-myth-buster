# NeuralMythBuster 

**NeuralMythBuster** is an educational and interactive tool designed to explore and understand the inner workings of Multilayer Perceptrons (MLP). Through a rich and dynamic graphical interface, users can manipulate weights, observe gradients, and visualize the decision boundary of a neural network in real-time.

## Features

- **Dynamic Visualization**: Graphical representation of the network (Input → Hidden → Output) with highlighting of selected neurons.
- **Direct Manipulation**: Modify weights and biases via the interface, with immediate loss updates.
- **Gradient Display**: Connection coloring based on gradients to understand how the network "learns".
- **Multi-Datasets**: Test the network on different datasets (Moons, Blobs, California Housing).
- **Weight History**: Visualize the evolution of weight matrices over iterations.
- **Desktop & Web Interface**: Available as a Dash web application and a CustomTkinter desktop application.

## Installation and Launch

### Launch with Docker (Recommended)

The easiest way to run NeuralMythBuster is using Docker Compose:

```bash
docker-compose up -d --build
```

- **Web Interface**: [http://localhost:8050](http://localhost:8050)
- **Backend API**: [http://localhost:8000](http://localhost:8000)

### Detailed Guide

For more information on usage and launching (including without Docker), please see the file: **[INSTRUCTIONS.md](./INSTRUCTIONS.md)**

## Project Structure

- `src/interface/`: Source code for the frontend part (Dash & CustomTkinter).
- `src/backend/`: Source code for the computation engine (FastAPI & Core NN).
- `src/nn_core.py`: "From scratch" implementation of the neural network.

## Technologies Used

- **Frontend**: Dash, Plotly, CustomTkinter.
- **Backend**: FastAPI, Uvicorn.
- **Computation**: NumPy.
- **Containerization**: Docker, Docker Compose.

## Documentation

The project is fully documented with Python docstrings and explanatory comments to facilitate understanding and contribution.

