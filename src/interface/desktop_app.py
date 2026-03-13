import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Configuration du thème
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class NeuralMythBuster(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Neural Myth Buster - Desktop")
        self.geometry("1100x700")

        # --- Grille principale (3 colonnes) ---
        # self.grid_columnconfigure(0, weight=1) # Panneau Gauche
        # self.grid_columnconfigure(1, weight=3) # Réseau Central
        # self.grid_columnconfigure(2, weight=1) # Panneau Droite

        self.grid_columnconfigure(0, weight=1)

        # On définit l'importance de chaque étage (ligne)
        self.grid_rowconfigure(0, weight=1) # Étage 1 : Paramètres (plus petit)
        self.grid_rowconfigure(1, weight=3) # Étage 2 : Le Réseau (doit prendre de la place)
        self.grid_rowconfigure(2, weight=2) # Étage 3 : Graphiques 2D

        # --- PANNEAU GAUCHE : Neurone ---
        self.left_panel = ctk.CTkFrame(self, corner_radius=15)
        self.left_panel.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        ctk.CTkLabel(self.left_panel, text="Neurone 3", font=("Roboto", 20, "bold")).pack(pady=10)
        ctk.CTkLabel(self.left_panel, text="Weights w :").pack(pady=5)

        self.weight_input = ctk.CTkEntry(self.left_panel, placeholder_text="0.62")
        self.weight_input.pack(pady=5, padx=10)

        self.modify_btn = ctk.CTkButton(self.left_panel, text="Modifier", command=self.on_modify)
        self.modify_btn.pack(pady=20)

        # --- ZONE CENTRALE : Graphique Réseau ---
        self.center_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.center_panel.grid(row=0, column=1, sticky="nsew")

        # Intégration Matplotlib
        self.fig, self.ax = plt.subplots(figsize=(5, 4), facecolor='#242424')
        self.draw_network_placeholder()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.center_panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        # --- PANNEAU DROITE : Stats ---
        self.right_panel = ctk.CTkFrame(self, corner_radius=15)
        self.right_panel.grid(row=0, column=2, padx=20, pady=20, sticky="nsew")

        ctk.CTkLabel(self.right_panel, text="Loss :").pack(pady=10)
        self.loss_label = ctk.CTkLabel(self.right_panel, text="0.003746", font=("Roboto", 24), text_color="#2ecc71")
        self.loss_label.pack(pady=5)

        self.play_btn = ctk.CTkButton(self.right_panel, text="▶", width=60, height=60,
                                     corner_radius=30, fg_color="#e74c3c", hover_color="#c0392b")
        self.play_btn.pack(side="bottom", pady=30)

    def draw_network_placeholder(self):
        """Dessine un réseau simplifié avec Matplotlib"""
        self.ax.clear()
        self.ax.set_facecolor('#242424')
        # On dessine quelques neurones
        x = [0, 1, 1, 1, 2]
        y = [0, 1, 0, -1, 0]
        self.ax.scatter(x, y, s=500, c='white', edgecolors='gray', zorder=3)
        self.ax.axis('off')
        self.fig.tight_layout()

    def on_modify(self):
        """Action au clic sur modifier"""
        val = self.weight_input.get()
        print(f"Modification du poids : {val}")
        # Ici tu appelles tes méthodes de NeuralNetwork
        self.loss_label.configure(text=f"{np.random.random()/100:.6f}")

if __name__ == "__main__":
    app = NeuralMythBuster()
    app.mainloop()