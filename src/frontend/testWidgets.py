from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget
)

app = QApplication([])

# Créer une fenêtre
window = QMainWindow()
window.setWindowTitle("Interface avec widgets")
window.setGeometry(100, 100, 400, 300)

# Créer un widget central et un layout
central_widget = QWidget()
layout = QVBoxLayout()

# Ajouter des widgets
label = QLabel("Entrez votre nom :")
line_edit = QLineEdit()
button = QPushButton("Dire bonjour")

# Ajouter les widgets au layout
layout.addWidget(label)
layout.addWidget(line_edit)
layout.addWidget(button)

# Définir le layout pour le widget central
central_widget.setLayout(layout)
window.setCentralWidget(central_widget)

# Définir une action pour le clic sur le bouton
def say_hello():
    name = line_edit.text()
    if name:
        label.setText(f"Bonjour, {name} !")
    else:
        label.setText("Entrez votre nom :")

button.clicked.connect(say_hello)

# Afficher la fenêtre
window.show()

# Lancer la boucle d'événements
app.exec()
