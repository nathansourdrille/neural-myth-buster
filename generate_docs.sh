#!/usr/bin/env bash
# generate_docs.sh — Automatisation radicale de la doc

echo "🚀 Étape 1 : Injection automatique des docstrings (Format Google)..."
# On cible src/ pour créer les structures manquantes
pyment -w -p google src/

echo "🧹 Étape 2 : Nettoyage des fichiers de patch résiduels..."
find src/ -name "*.patch" -type f -delete

echo "📊 Étape 3 : Rapport final de couverture..."
interrogate -v src/

echo "✨ Fini ! Ton code est maintenant structuré (même si tu n'as rien écrit)."
