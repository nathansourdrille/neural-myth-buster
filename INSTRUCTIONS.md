# NeuralMythBuster — Launch Guide

This document explains how to launch and use the NeuralMythBuster project.

## Prerequisites

- **Docker** and **Docker Compose** installed on your machine.

## Launching with Docker Compose

To launch the entire application (Backend + Frontend), use the following command at the root of the project:

```bash
docker-compose up -d --build
```

### Accessing the Interfaces

Once the containers have started:

- **Web Interface (Frontend)**: [http://localhost:8050](http://localhost:8050)
- **API (Backend)**: [http://localhost:8000](http://localhost:8000)
- **API Documentation (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)

## Using the Interface

1. **Network Configuration**: Use the dashboard at the bottom of the page to add/remove layers or neurons.
2. **Weight Adjustment**: Select a neuron in the central graph to view and modify its weights in the left panel.
3. **Execution**: Click the **▶ (Forward)** button to run a pass on the current data point. The loss and gradients will be updated.
4. **Dataset**: Change the dataset or generate a new one via the controls on the bottom right.

## Local Launch (Development)

If you wish to launch the services without Docker:

### 1. Backend
```bash
# Install dependencies
pip install -r requirements.txt
# Launch the server
export PYTHONPATH=$PYTHONPATH:.
python src/backend/main.py
```

### 2. Frontend
```bash
# Launch the Dash application
export PYTHONPATH=$PYTHONPATH:.
python src/interface/web_app.py
```

The interface will be available at [http://localhost:8050](http://localhost:8050).

## Stopping the Project

To stop the Docker containers:

```bash
docker-compose down
```
