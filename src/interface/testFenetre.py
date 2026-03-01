from PyQt6.QtWidgets import QApplication, QMainWindow
# sudo apt-get install libxcb-cursor0

app = QApplication([])

# Créer une fenêtre
window = QMainWindow()
window.setWindowTitle("Ma première fenêtre PyQt")
window.setGeometry(100, 100, 400, 300)  # (x, y, largeur, hauteur)

# Afficher la fenêtre
window.show()

# Lancer la boucle d'événements
app.exec()