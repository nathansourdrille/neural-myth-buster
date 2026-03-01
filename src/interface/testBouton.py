from PyQt6.QtWidgets import QApplication, QMainWindow, QPushButton, QMessageBox

app = QApplication([])

# Créer une fenêtre
window = QMainWindow()
window.setWindowTitle("Bouton avec PyQt")
window.setGeometry(100, 100, 400, 300)

# Ajouter un bouton
button = QPushButton("Cliquez-moi !", window)
button.move(150, 130)  # Positionner le bouton

# Définir une action pour le clic sur le bouton
def on_button_click():
    QMessageBox.information(window, "Message", "Bouton cliqué !")

button.clicked.connect(on_button_click)

# Afficher la fenêtre
window.show()

# Lancer la boucle d'événements
app.exec()
