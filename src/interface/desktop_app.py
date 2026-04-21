import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Configuration du thème
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class NeuralMythBuster(ctk.CTk):
    """ """
    # def __init__(self):
    #     super().__init__()

    #     self.title("Neural Myth Buster - Desktop")
    #     self.geometry("1100x700")

    #     # --- Grille principale (3 colonnes) ---
    #     # self.grid_columnconfigure(0, weight=1) # Panneau Gauche
    #     # self.grid_columnconfigure(1, weight=3) # Réseau Central
    #     # self.grid_columnconfigure(2, weight=1) # Panneau Droite

    #     self.grid_columnconfigure(0, weight=4)

    #     # On définit l'importance de chaque étage (ligne)
    #     self.grid_rowconfigure(0, weight=4) # Étage 1 : Paramètres (plus petit)
    #     self.grid_rowconfigure(1, weight=1) # Étage 2 : Le Réseau (doit prendre de la place)

    #     # --- ZONE CENTRALE : Graphique Réseau ---
    #     self.center_panel = ctk.CTkFrame(self, fg_color="transparent")
    #     self.center_panel.grid(row=0, column=0, sticky="nsew")

    #     self.center_panel.grid_columnconfigure(0, weight=4)
    #     self.center_panel.grid_columnconfigure(1, weight=1)

    #     # Intégration Matplotlib
    #     self.fig, self.ax = plt.subplots(figsize=(5, 4), facecolor='#242424')
    #     self.draw_network_placeholder()

    #     self.graph = ctk.CTkFrame(self.center_panel, fg_color="transparent")
    #     self.graph.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

    #     self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph)
    #     self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    #     # --- PANNEAU DROITE : Stats ---
    #     loss_params = ctk.CTkFrame(self.center_panel, fg_color="transparent")
    #     loss_params.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

    #     loss_params.grid_columnconfigure(0, weight=4)
    #     loss_params.grid_rowconfigure(0, weight=2)
    #     loss_params.grid_rowconfigure(1, weight=2)

    #     label = ctk.CTkFrame(loss_params, corner_radius=15)
    #     label.grid(row=0, sticky="nsew")

    #     loss = ctk.CTkFrame(loss_params, corner_radius=15)
    #     loss.grid(row=1, pady=10, sticky="nsew")

    #     ctk.CTkLabel(label, text="Label :").pack(pady=10)
    #     ctk.CTkLabel(loss, text="Loss :").pack(pady=10)
    #     # self.loss_label = ctk.CTkLabel(self.right_panel, text="0.003746", font=("Roboto", 24), text_color="#2ecc71")
    #     # self.loss_label.pack(pady=5)

    #     # self.play_btn = ctk.CTkButton(self.right_panel, text="▶", width=60, height=60,
    #     #                              corner_radius=30, fg_color="#e74c3c", hover_color="#c0392b")
    #     # self.play_btn.pack(side="bottom", pady=30)

    #     # --- PANNEAU GAUCHE : Neurone ---
    #     self.left_panel = ctk.CTkFrame(self, corner_radius=15)
    #     self.left_panel.grid(row=1, column=0, padx=20, pady=20, sticky="nsew")

    #     dashboard = self.left_panel

    #     dashboard.grid_columnconfigure(0, weight=2)
    #     dashboard.grid_columnconfigure(1, weight=3)
    #     dashboard.grid_columnconfigure(2, weight=1)

    #     neuron_w = ctk.CTkFrame(dashboard, fg_color="transparent")
    #     neuron_w.grid(row=0, column=0)

    #     param_func = ctk.CTkFrame(dashboard, fg_color="transparent")
    #     param_func.grid(row=0, column=1)

    #     gradient = ctk.CTkFrame(dashboard, fg_color="transparent")
    #     gradient.grid(row=0, column=2)

    #     ctk.CTkLabel(neuron_w, text="Neurone 3", font=("Roboto", 20, "bold")).pack(pady=10)
    #     ctk.CTkLabel(neuron_w, text="Weights w :").pack(pady=5)

    #     self.weight_input = ctk.CTkEntry(neuron_w, placeholder_text="0.62")
    #     self.weight_input.pack(pady=5, padx=10)

    #     self.modify_btn = ctk.CTkButton(neuron_w, text="Modifier", command=self.on_modify)
    #     self.modify_btn.pack(pady=20)

    #     ctk.CTkLabel(param_func, text="Fonctions", font=("Roboto", 20, "bold")).pack(pady=10)
    #     ctk.CTkLabel(gradient, text="Aide", font=("Roboto", 20, "bold")).pack(pady=10)

    def __init__(self):
        """ """
        super().__init__()

        self.title("Neural Myth Buster - Desktop")
        self.geometry("1100x700")

        # --- Structure Principale 2 lignes ---
        self.grid_columnconfigure(0, weight=4)

        self.grid_rowconfigure(0, weight=4) # pour le graphe et les résultats
        self.grid_rowconfigure(1, weight=1) # pour le dashboard

        # Première ligne
        self.main_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.main_panel.grid(row=0, column=0, pady=20, sticky="nsew")

        self.main_panel.grid_columnconfigure(0, weight=4)
        self.main_panel.grid_columnconfigure(1, weight=1)

        # Deuxième ligne
        self.dashboard = ctk.CTkFrame(self)
        self.dashboard.grid(row=1, column=0, sticky="nsew")

        self.dashboard.grid_columnconfigure(0, weight=2)
        self.dashboard.grid_columnconfigure(1, weight=2)
        self.dashboard.grid_columnconfigure(2, weight=1)

        # --- Élément de la première ligne ---
        # Schéma du réseau de neurones
        self.fig, self.ax = plt.subplots(figsize=(5, 4), facecolor='#242424')
        self.draw_network_placeholder()

        self.graph = ctk.CTkFrame(self.main_panel, fg_color="transparent")
        self.graph.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        # Résultats
        self.results_panel = ctk.CTkFrame(self.main_panel, fg_color="transparent")
        self.results_panel.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self.results_panel.grid_columnconfigure(0, weight=4)
        self.results_panel.grid_rowconfigure(0, weight=2)
        self.results_panel.grid_rowconfigure(1, weight=2)
        self.results_panel.grid_rowconfigure(2, weight=1)

        label = ctk.CTkFrame(self.results_panel, corner_radius=15)
        label.grid(row=0, sticky="nsew")

        loss = ctk.CTkFrame(self.results_panel, corner_radius=15)
        loss.grid(row=1, pady=10, sticky="nsew")

        ctk.CTkLabel(label, text="Label :").pack(pady=10)
        ctk.CTkLabel(loss, text="Loss :").pack(pady=10)

        self.play_btn = ctk.CTkButton(self.results_panel, text="▶", width=60, height=60,
                                     corner_radius=30, fg_color="#e74c3c", hover_color="#c0392b")
        self.play_btn.grid(row=2, pady=30)

        # --- Dashboard 2e ligne ---
        self.neuron_w = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        self.neuron_w.grid(row=0, column=0)

        ctk.CTkLabel(self.neuron_w, text="Neurone 3", font=("Roboto", 20, "bold")).pack(pady=10)
        ctk.CTkLabel(self.neuron_w, text="Weights w :").pack(pady=5)

        self.weight_input = ctk.CTkEntry(self.neuron_w, placeholder_text="0.62")
        self.weight_input.pack(pady=5, padx=10)

        self.modify_btn = ctk.CTkButton(self.neuron_w, text="Modifier", command=self.on_modify)
        self.modify_btn.pack(pady=20)

        param_func = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        param_func.grid(row=0, column=1)
        ctk.CTkLabel(param_func, text="Fonctions", font=("Roboto", 20, "bold")).pack(pady=10)

        gradient = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        gradient.grid(row=0, column=2)
        ctk.CTkLabel(gradient, text="Aide", font=("Roboto", 20, "bold")).pack(pady=10)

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