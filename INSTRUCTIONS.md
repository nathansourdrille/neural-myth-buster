# NeuralMythBuster — Guide de Lancement

Ce document explique comment lancer et utiliser le projet NeuralMythBuster.

## Prérequis

- **Docker** et **Docker Compose** installés sur votre machine.

## Lancement avec Docker Compose

Pour lancer l'ensemble de l'application (Backend + Frontend), utilisez la commande suivante à la racine du projet :

```bash
docker-compose up -d --build
```

### Accès aux interfaces

Une fois les conteneurs démarrés :

- **Interface Web (Frontend)** : [http://localhost:8050](http://localhost:8050)
- **API (Backend)** : [http://localhost:8000](http://localhost:8000)
- **Documentation API (Swagger)** : [http://localhost:8000/docs](http://localhost:8000/docs)

## Utilisation de l'interface

1. **Configuration du réseau** : Utilisez le tableau de bord en bas de page pour ajouter/supprimer des couches ou des neurones.
2. **Réglage des poids** : Sélectionnez un neurone dans le graphe central pour afficher et modifier ses poids dans le panneau de gauche.
3. **Exécution** : Cliquez sur le bouton **▶ (Forward)** pour lancer un passage sur le point de données actuel. La perte (loss) et les gradients seront mis à jour.
4. **Dataset** : Changez de dataset ou générez-en un nouveau via les contrôles en bas à droite.

## Lancement Local (Développement)

Si vous souhaitez lancer les services sans Docker :

### 1. Backend
```bash
# Installation des dépendances
pip install -r requirements.txt
# Lancement du serveur
export PYTHONPATH=$PYTHONPATH:.
python src/backend/main.py
```

### 2. Frontend
```bash
# Lancement de l'application Dash
export PYTHONPATH=$PYTHONPATH:.
python src/interface/web_app.py
```

L'interface sera disponible sur [http://localhost:8050](http://localhost:8050).

## Arrêt du projet

Pour arrêter les conteneurs Docker :

```bash
docker-compose down
```
