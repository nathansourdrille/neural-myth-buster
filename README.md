# NeuralMythBuster 

**NeuralMythBuster** is an interactive educational tool designed to explore and understand the inner workings of Multilayer Perceptrons (MLPs). Through an interactive interface, users can manipulate weights, observe gradients, and visualize the decision boundary of a neural network in real-time.

## What is a Neural Network?

A Neural Network (specifically a Multilayer Perceptron or MLP) is a mathematical model inspired by the human brain, designed to recognize patterns in data. It consists of layers of interconnected "neurons":
- **Input Layer**: Receives the raw data (like coordinates on a graph).
- **Hidden Layers**: Process the data by applying "weights" (importance of a connection), "biases" (offsets), and "activation functions" (which introduce non-linearity, allowing the network to solve complex problems).
- **Output Layer**: Produces the final prediction (e.g., classifying a point as red or blue).

**How does it learn?** 
Learning occurs through a process called **Backpropagation**. When the network makes a prediction, it compares its output to the true answer and calculates the "Loss" (error). It then works backwards through the network to compute "Gradients" for every weight and bias. A gradient simply tells the network: *"Should this weight increase or decrease to make the error smaller?"* In a standard neural network, an algorithm (like Gradient Descent) automatically adjusts these weights. **However, in NeuralMythBuster, you are the algorithm!**

## Project Purpose

The goal of NeuralMythBuster is to **demystify this learning process** by putting the user in charge of the training. Instead of treating a neural network as a "black box" that trains itself, this tool stops right after computing the gradients (the hints) and lets you do the rest. 

Here is how you play the role of the optimizer:
1. **The Network does the math**: You click "Forward Pass", and the app computes the prediction and the error (loss). It then calculates the gradients and colors the connections (Red = increase weight, Blue = decrease weight).
2. **You do the learning**: The app **does not** update the weights automatically. It is entirely up to you to manually tweak the weights based on the visual hints to successfully lower the loss. 
3. **Understand the impact**: By manually changing a weight, you see exactly how data flows and how the network's decision boundary (the map background) evolves in real-time.

## Features

- **Dynamic Visualization**: Graphical representation of the network with highlighting of selected neurons.
- **Direct Manipulation**: Modification of weights and biases via the interface, with immediate updating of the loss.
- **Gradient Display**: Coloration of connections based on gradients to understand how the network "learns".
- **Multi-Datasets**: Test the network on different datasets (Moons, Blobs, California Housing).
- **Weight History**: Visualize the evolution of weight matrices over iterations.

## Prerequisites

- **Docker** and **Docker Compose** installed on your machine.

## Launching with Docker Compose (Recommended)

To launch the entire application (Backend + Frontend), use the following command at the root of the project:

```bash
docker-compose up -d --build
```

### Accessing the Interfaces

Once the containers are running:

- **Web Interface (Frontend)**: [http://localhost:8050](http://localhost:8050)

## How to Use the Interface

The interface allows you to interactively explore how a neural network learns. Here is a breakdown of the key features:

### 1. Network Architecture
You can modify the structure of the neural network using the dashboard on the left side:
- **Add/Remove Layers**: Click on `+ Layer` or `- Layer` to add or remove hidden layers.
- **Add/Remove Neurons**: Click on `+ Neuron` or `- Neuron` to add or remove neurons in the currently selected layer.
- **Activations and Loss**: You can select the activation function (Sigmoid, ReLU, Tanh) for the selected layer, and choose the overall Loss Function (Binary Cross-Entropy or MSE).

### 2. Interacting with Neurons and Weights
- **Selecting a Neuron**: Click on any circular node (neuron) in the central graph. The dashboard on the left will update to show the properties of this specific neuron.
- **Adjusting Weights**: Once a neuron is selected, you can adjust its incoming weights (w) and bias using the `+` and `-` buttons in the left panel, or by typing directly into the input fields.

### 3. Understanding the Network Graph
- **Edge Thickness**: Represents the magnitude of the weight. Thicker lines mean stronger connections.
- **Edge Color (Gradients)**: If "Show gradients" is checked, the edges will be colored based on the learning gradient:
  - **Blue (Positive Gradient)**: The weight should be decreased to minimize the loss.
  - **Red (Negative Gradient)**: The weight should be increased to minimize the loss.
- **Hovering**: You can hover over elements for more details.

### 4. Running the Network
- **Forward Pass**: Click the **▶ (Forward)** button at the bottom right. This will run the current data point through the network, compute the loss, and calculate the gradients. The edge colors will update to show you how the weights should change.
- **Next Point**: Click "Next Point" to fetch the next data sample from the dataset.

### 5. Datasets and Map
- **Changing Datasets**: Use the dropdown at the bottom right to switch between different datasets (Moons, Blobs, California Housing), then click "Generate".
- **Visualizing the Map**: You can click on the dataset mini-map to open a modal that shows the full 2D space. The background colors represent the network's current decision boundary (how it classifies points across the space). You can move around and zoom in on this map.

### 6. Results and History
- **Loss Badge**: Displays the current error of the network on the current point. Colors range from Green (Excellent) to Red (Bad).
- **Weight Matrix History**: Click the button in the top right to view how the weights have evolved over time across iterations.

## Local Launch (Development)

If you wish to run the services without Docker:

### 1. Backend
```bash
# Install dependencies
pip install -r requirements.txt
# Run the server
export PYTHONPATH=$PYTHONPATH:.
python src/backend/main.py
```

### 2. Frontend
```bash
# Run the Dash application
export PYTHONPATH=$PYTHONPATH:.
python src/interface/web_app.py
```

The interface will be available at [http://localhost:8050](http://localhost:8050).

## Stopping the Project

To stop the Docker containers:

```bash
docker-compose down
```

## Project Structure

- `src/interface/`: Source code for the frontend part (Dash).
- `src/backend/`: Source code for the compute engine (FastAPI & Core NN).
- `src/backend/nn_core.py`: "From scratch" implementation of the neural network.

## Documentation

The project is fully documented with Python docstrings and explanatory comments to facilitate understanding and contribution.
