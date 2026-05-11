"""
NeuralMythBuster — Interface Desktop (CustomTkinter)

Ce module définit une interface graphique de bureau utilisant la bibliothèque CustomTkinter.
Elle permet de visualiser un réseau de neurones simplifié, d'afficher des résultats de perte
et de modifier manuellement les poids d'un neurone.
"""

import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Configuration globale du thème CustomTkinter
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class NeuralMythBuster(ctk.CTk):
    """
    Classe principale de l'application desktop NeuralMythBuster.
    Hérite de ctk.CTk pour créer la fenêtre principale.
    """

    def __init__(self):
        """
        Initialise la fenêtre, configure la grille et construit les composants UI.
        """
        super().__init__()

        self.title("Neural Myth Buster - Desktop")
        self.geometry("1100x700")

        # --- Structure Principale (2 lignes) ---
        self.grid_columnconfigure(0, weight=4)

        self.grid_rowconfigure(0, weight=4) # Ligne 0 : Graphe et Résultats
        self.grid_rowconfigure(1, weight=1) # Ligne 1 : Tableau de bord (Dashboard)

        # --- Première ligne (Main Panel) ---
        self.main_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.main_panel.grid(row=0, column=0, pady=20, sticky="nsew")

        self.main_panel.grid_columnconfigure(0, weight=4)
        self.main_panel.grid_columnconfigure(1, weight=1)

        # Zone du graphique (Matplotlib)
        self.fig, self.ax = plt.subplots(figsize=(5, 4), facecolor='#242424')
        self.draw_network_placeholder()

        self.graph = ctk.CTkFrame(self.main_panel, fg_color="transparent")
        self.graph.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        # Zone des résultats (Label, Loss)
        self.results_panel = ctk.CTkFrame(self.main_panel, fg_color="transparent")
        self.results_panel.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self.results_panel.grid_columnconfigure(0, weight=4)
        self.results_panel.grid_rowconfigure(0, weight=2)
        self.results_panel.grid_rowconfigure(1, weight=2)
        self.results_panel.grid_rowconfigure(2, weight=1)

        label_frame = ctk.CTkFrame(self.results_panel, corner_radius=15)
        label_frame.grid(row=0, sticky="nsew")

        loss_frame = ctk.CTkFrame(self.results_panel, corner_radius=15)
        loss_frame.grid(row=1, pady=10, sticky="nsew")

        ctk.CTkLabel(label_frame, text="Label :").pack(pady=10)
        ctk.CTkLabel(loss_frame, text="Loss :").pack(pady=10)

        # Bouton Play pour lancer une simulation
        self.play_btn = ctk.CTkButton(self.results_panel, text="▶", width=60, height=60,
                                     corner_radius=30, fg_color="#e74c3c", hover_color="#c0392b")
        self.play_btn.grid(row=2, pady=30)

        # --- Deuxième ligne (Dashboard) ---
        self.dashboard = ctk.CTkFrame(self)
        self.dashboard.grid(row=1, column=0, sticky="nsew")

        self.dashboard.grid_columnconfigure(0, weight=2)
        self.dashboard.grid_columnconfigure(1, weight=2)
        self.dashboard.grid_columnconfigure(2, weight=1)

        # Section Neurone : modification des poids
        self.neuron_w_frame = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        self.neuron_w_frame.grid(row=0, column=0)

        ctk.CTkLabel(self.neuron_w_frame, text="Neurone 3", font=("Roboto", 20, "bold")).pack(pady=10)
        ctk.CTkLabel(self.neuron_w_frame, text="Weights w :").pack(pady=5)

        self.weight_input = ctk.CTkEntry(self.neuron_w_frame, placeholder_text="0.62")
        self.weight_input.pack(pady=5, padx=10)

        self.modify_btn = ctk.CTkButton(self.neuron_w_frame, text="Modifier", command=self.on_modify)
        self.modify_btn.pack(pady=20)

        # Section Fonctions (placeholder)
        param_func_frame = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        param_func_frame.grid(row=0, column=1)
        ctk.CTkLabel(param_func_frame, text="Fonctions", font=("Roboto", 20, "bold")).pack(pady=10)

        # Section Aide (placeholder)
        help_frame = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        help_frame.grid(row=0, column=2)
        ctk.CTkLabel(help_frame, text="Aide", font=("Roboto", 20, "bold")).pack(pady=10)

    def draw_network_placeholder(self):
        """
        Dessine une représentation simplifiée d'un réseau de neurones avec Matplotlib.
        """
        self.ax.clear()
        self.ax.set_facecolor('#242424')
        # Coordonnées arbitraires pour les neurones
        x = [0, 1, 1, 1, 2]
        y = [0, 1, 0, -1, 0]
        self.ax.scatter(x, y, s=500, c='white', edgecolors='gray', zorder=3)
        self.ax.axis('off')
        self.fig.tight_layout()

    def on_modify(self):
        """
        Action déclenchée lors du clic sur le bouton 'Modifier'.
        Récupère la valeur saisie et simule une mise à jour.
        """
        val = self.weight_input.get()
        print(f"Modification du poids : {val}")
        # Simulation d'un changement de perte (loss)
        # self.loss_label.configure(text=f"{np.random.random()/100:.6f}") # Nécessite la référence correcte

if __name__ == "__main__":
    app = NeuralMythBuster()
    app.mainloop()