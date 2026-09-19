import random
import tkinter as tk
from tkinter import ttk
import numpy as np


class Frame2D(tk.Frame):
    COLORS = {"X": "#e74c3c", "Y": "#27ae60"}

    def __init__(self, master):
        super().__init__(master, bg="#f5f6fa")
        self.is_right = True
        self.answered = False

        self._build_ui()
        self.new_round()

    def _build_ui(self):
        header = tk.Label(
            self,
            text="Часть 2. Двумерная система координат",
            font=("Segoe UI", 14, "bold"),
            bg="#f5f6fa",
            fg="#2c3e50",
        )
        header.pack(pady=(10, 5))

        self.cv = tk.Canvas(
            self,
            width=420,
            height=420,
            bg="white",
            highlightthickness=1,
            highlightbackground="#bdc3c7",
        )
        self.cv.pack(pady=5)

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

        self.status = tk.Label(
            self, text="", font=("Segoe UI", 11, "bold"), bg="#f5f6fa"
        )
        self.status.pack(pady=5)

        ttk.Button(self, text="Новый раунд", command=self.new_round).pack(pady=5)

    def new_round(self):
        self.answered = False
        self.is_right = random.choice([True, False])
        angle = random.uniform(0, 2 * np.pi)

        cx, cy = 210, 210
        L = 140

        # В экранных координатах Y направлен вниз, поэтому знак Y инвертируем
        # Базовая ориентация (правая): ось X -> вправо, ось Y -> вверх
        ex = np.array([np.cos(angle), -np.sin(angle)])  # экранные координаты
        ey = np.array([-np.sin(angle), -np.cos(angle)])  # повёрнутая "вверх"

        if not self.is_right:
            # Левая: зеркалим ось Y
            ey = -ey

        self.cv.delete("all")
        # сетка-ориентир
        for gx in range(0, 421, 40):
            self.cv.create_line(gx, 0, gx, 420, fill="#ecf0f1")
            self.cv.create_line(0, gx, 420, gx, fill="#ecf0f1")

        def draw_axis(vec, color, label):
            x2 = cx + vec[0] * L
            y2 = cy + vec[1] * L
            self.cv.create_line(
                cx,
                cy,
                x2,
                y2,
                fill=color,
                width=4,
                arrow=tk.LAST,
                arrowshape=(16, 20, 6),
            )
            self.cv.create_text(
                x2 + vec[0] * 14,
                y2 + vec[1] * 14,
                text=label,
                fill=color,
                font=("Segoe UI", 14, "bold"),
            )

        draw_axis(ex, self.COLORS["X"], "X")
        draw_axis(ey, self.COLORS["Y"], "Y")

        self.status.config(text="Ваш ответ?", fg="#34495e")
        self.btn_right.config(state="normal")
        self.btn_left.config(state="normal")

    def check(self, user_says_right: bool):
        if self.answered:
            return
        self.answered = True
        if user_says_right == self.is_right:
            self.status.config(text="✔ Верно!", fg="#27ae60")
        else:
            real = "правая" if self.is_right else "левая"
            self.status.config(
                text=f"✘ Неверно. Правильный ответ: {real}.", fg="#c0392b"
            )
        self.btn_right.config(state="disabled")
        self.btn_left.config(state="disabled")
