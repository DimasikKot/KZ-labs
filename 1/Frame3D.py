import random
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from random_rotation_3d import random_rotation_3d


class Frame3D(tk.Frame):
    COLORS = {"X": "#e74c3c", "Y": "#27ae60", "Z": "#2980b9"}

    def __init__(self, master):
        super().__init__(master)
        self.is_right = True
        self.rotation = np.eye(3)
        self.answered = False
        self.v_local = {}  # направления осей в базовой системе
        self.cam_local = np.array([0.0, 0.0, 1.0])

        self._build_ui()
        self.new_round()

    def _build_ui(self):
        header = tk.Label(self, text="Часть 1. Трёхмерная система координат")
        header.pack(pady=(10, 5))

        self.fig = Figure(figsize=(5, 5), dpi=120)
        self.ax = self.fig.add_subplot(111, projection="3d")

        try:
            self.ax.computed_zorder = False
        except AttributeError:
            pass

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(pady=5)

        btns = tk.Frame(self, bg="#f5f6fa")
        btns.pack(pady=10)
        self.btn_right = ttk.Button(
            btns, text="Правая", width=15, command=lambda: self.check(True)
        )
        self.btn_left = ttk.Button(
            btns, text="Левая", width=15, command=lambda: self.check(False)
        )
        self.btn_right.grid(row=0, column=0, padx=5)
        self.btn_left.grid(row=0, column=1, padx=5)

        self.status = tk.Label(self, text="")
        self.status.pack(pady=5)

        ttk.Button(self, text="Новый раунд", command=self.new_round).pack(pady=5)

    def check(self, user_says_right: bool):
        if self.answered:
            return
        self.answered = True
        real = "правая" if self.is_right else "левая"
        if user_says_right == self.is_right:
            self.status.config(text=f"верно, {real}", fg="#27ae60")
        else:
            self.status.config(text=f"неверно. правильный ответ: {real}.", fg="#c0392b")
        self.btn_right.config(state="disabled")
        self.btn_left.config(state="disabled")

    def new_round(self):
        self.answered = False
        self.is_right = random.choice([True, False])
        self.rotation = random_rotation_3d()

        # Базовая (правая) система
        axes = {
            "X": np.array([1, 0, 0]),
            "Y": np.array([0, 1, 0]),
            "Z": np.array([0, 0, 1]),
        }
        if not self.is_right:
            # Левая система: инвертируем ось Z (зеркальное отражение)
            axes["Z"] = -axes["Z"]

        # Применяем поворот
        for k in axes:
            axes[k] = self.rotation @ axes[k]

        self.ax.clear()
        for name, v in axes.items():
            self.ax.quiver(
                0,
                0,
                0,
                v[0],
                v[1],
                v[2],
                color=self.COLORS[name],
                arrow_length_ratio=0.15,
                linewidth=3,
            )
            self.ax.text(
                v[0] * 1.15,
                v[1] * 1.15,
                v[2] * 1.15,
                name,
                color=self.COLORS[name],
                fontsize=14,
                fontweight="bold",
            )

        self.ax.set_xlim(-1.5, 1.5)
        self.ax.set_ylim(-1.5, 1.5)
        self.ax.set_zlim(-1.5, 1.5)
        self.ax.set_box_aspect([1, 1, 1])
        self.ax.set_axis_off()
        self.ax.set_title("Определите ориентацию системы", fontsize=10)

        self.status.config(text="Ваш ответ?", fg="#34495e")
        self.btn_right.config(state="normal")
        self.btn_left.config(state="normal")
        self.canvas.draw()
