# NeuralMythBuster 

**NeuralMythBuster** est un outil pédagogique et interactif permettant d'explorer et de comprendre le fonctionnement interne des perceptrons multicouches (MLP). Grâce à une interface graphique riche et dynamique, les utilisateurs peuvent manipuler les poids, observer les gradients et visualiser la frontière de décision d'un réseau de neurones en temps réel.

## Fonctionnalités

- **Visualisation Dynamique** : Représentation graphique du réseau (Input → Hidden → Output) avec mise en évidence des neurones sélectionnés.
- **Manipulation Directe** : Modification des poids et des biais via l'interface, avec mise à jour immédiate de la perte (loss).
- **Affichage des Gradients** : Coloration des connexions basée sur les gradients pour comprendre comment le réseau "apprend".
- **Multi-Datasets** : Testez le réseau sur différents jeux de données (Moons, Blobs, California Housing).
- **Historique des Poids** : Visualisez l'évolution des matrices de poids au fil des itérations.
- **Interface Bureau & Web** : Disponible en tant qu'application Dash web et application desktop CustomTkinter.

## Installation et Lancement

### Lancement avec Docker (Recommandé)

Le moyen le plus simple de lancer NeuralMythBuster est d'utiliser Docker Compose :

```bash
docker-compose up -d --build
```

- **Interface Web** : [http://localhost:8050](http://localhost:8050)
- **API Backend** : [http://localhost:8000](http://localhost:8000)

### Guide détaillé

Pour plus d'informations sur l'utilisation et le lancement (y compris sans Docker), veuillez consulter le fichier : **[INSTRUCTIONS.md](./INSTRUCTIONS.md)**

## Structure du Projet

- `src/interface/` : Code source de la partie frontend (Dash & CustomTkinter).
- `src/backend/` : Code source du moteur de calcul (FastAPI & Core NN).
- `src/nn_core.py` : Implémentation "from scratch" du réseau de neurones.

## Technologies Utilisées

- **Frontend** : Dash, Plotly, CustomTkinter.
- **Backend** : FastAPI, Uvicorn.
- **Calcul** : NumPy.
- **Containerisation** : Docker, Docker Compose.

## Documentation

Le projet est entièrement documenté avec des docstrings Python et des commentaires explicatifs pour faciliter la compréhension et la contribution.


