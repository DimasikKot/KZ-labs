import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import random


# ---------- Утилиты ----------
def rotation_matrix_3d(axis: str, angle_deg: float) -> np.ndarray:
    """Матрица поворота вокруг оси X/Y/Z."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def random_rotation_3d() -> np.ndarray:
    """Случайный поворот: три случайных угла по трём осям."""
    R = np.eye(3)
    for axis in ("x", "y", "z"):
        R = rotation_matrix_3d(axis, random.uniform(-180, 180)) @ R
    return R


# ---------- 3D часть ----------
class Part3D(tk.Frame):
    COLORS = {"X": "#e74c3c", "Y": "#27ae60", "Z": "#2980b9"}

    def __init__(self, master):
        super().__init__(master, bg="#f5f6fa")
        self.is_right = True  # правильный ответ
        self.rotation = np.eye(3)
        self.answered = False

        self._build_ui()
        self.new_round()

    def _build_ui(self):
        header = tk.Label(
            self,
            text="Часть 1. Трёхмерная система координат",
            font=("Segoe UI", 14, "bold"),
            bg="#f5f6fa",
            fg="#2c3e50",
        )
        header.pack(pady=(10, 5))

        # График
        self.fig = Figure(figsize=(5, 5), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(pady=5)

        # Кнопки ответа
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

    def check(self, user_says_right: bool):
        if self.answered:
            return
        self.answered = True
        correct = user_says_right == self.is_right
        if correct:
            self.status.config(text="✔ Верно!", fg="#27ae60")
        else:
            real = "правая" if self.is_right else "левая"
            self.status.config(
                text=f"✘ Неверно. Правильный ответ: {real}.", fg="#c0392b"
            )
        self.btn_right.config(state="disabled")
        self.btn_left.config(state="disabled")

    def new_round_old(self):
        self.answered = False
        self.is_right = random.choice([True, False])
        self.rotation = random_rotation_3d()

        # Базовая (правая) система
        axes = {
            "X": np.array([1.0, 0.0, 0.0]),
            "Y": np.array([0.0, 1.0, 0.0]),
            "Z": np.array([0.0, 0.0, 1.0]),
        }
        if not self.is_right:
            # Левая система: инвертируем ось Z
            axes["Z"] = -axes["Z"]

        # Применяем поворот ко всем осям
        for k in axes:
            axes[k] = self.rotation @ axes[k]

        self.ax.clear()

        # -----------------------------------------------------------
        # 1. ПОЛУПРОЗРАЧНЫЕ КООРДИНАТНЫЕ ПЛОСКОСТИ
        # -----------------------------------------------------------
        # Рисуем ДО осей, чтобы стрелки оказались «поверх» плоскостей.
        # Размер плоскости — чуть меньше длины стрелок, чтобы не мешать.
        s = 0.85

        # Плоскости задаются в базовой системе, потом поворачиваем каждую
        # точку угла той же матрицей поворота, что и оси.
        plane_defs = [
            # XY-плоскость (⊥ Z) — синеватая, в тон оси Z
            ([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], "#2980b9"),
            # YZ-плоскость (⊥ X) — красноватая, в тон оси X
            ([(0, -s, -s), (0, s, -s), (0, s, s), (0, -s, s)], "#e74c3c"),
            # ZX-плоскость (⊥ Y) — зеленоватая, в тон оси Y
            ([(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s)], "#27ae60"),
        ]

        for corners, color in plane_defs:
            rotated = [self.rotation @ np.asarray(c, dtype=float) for c in corners]
            poly = Poly3DCollection(
                [rotated],
                facecolor=color,
                edgecolor=color,
                alpha=0.08,  # едва заметная заливка
                linewidths=0.7,  # тонкий контур квадрата
            )
            self.ax.add_collection3d(poly)

        # -----------------------------------------------------------
        # 2. ДУГА ОТ X К Y на плоскости XY (в базовой системе)
        # -----------------------------------------------------------
        # Идёт по окружности радиуса 0.6 от точки X к точке Y.
        # Служит визуальной подсказкой для правила правой руки:
        # «крутим пальцы вдоль дуги — куда смотрит большой палец?»
        t = np.linspace(0, np.pi / 2, 60)
        r_arc = 0.6
        arc_base = np.vstack(
            [r_arc * np.cos(t), r_arc * np.sin(t), np.zeros_like(t)]
        )  # 3 × N
        arc = self.rotation @ arc_base  # поворачиваем дугу

        self.ax.plot(
            arc[0],
            arc[1],
            arc[2],
            color="#8e44ad",
            linewidth=1.6,
            linestyle="--",
            alpha=0.8,
        )

        # Маленькая стрелочка в конце дуги (показывает направление X → Y)
        self.ax.quiver(
            arc[0, -3],
            arc[1, -3],
            arc[2, -3],
            arc[0, -1] - arc[0, -3],
            arc[1, -1] - arc[1, -3],
            arc[2, -1] - arc[2, -3],
            color="#8e44ad",
            arrow_length_ratio=2.5,
            linewidth=1.6,
        )

        # -----------------------------------------------------------
        # 3. ОСИ
        # -----------------------------------------------------------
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
                v[0] * 1.18,
                v[1] * 1.18,
                v[2] * 1.18,
                name,
                color=self.COLORS[name],
                fontsize=14,
                fontweight="bold",
            )

        # -----------------------------------------------------------
        # 4. ОФОРМЛЕНИЕ СЦЕНЫ
        # -----------------------------------------------------------
        self.ax.set_xlim(-1.5, 1.5)
        self.ax.set_ylim(-1.5, 1.5)
        self.ax.set_zlim(-1.5, 1.5)

        # Скрываем «родные» оси matplotlib, чтобы они не мешали
        self.ax.set_axis_off()

        # Одинаковый масштаб по всем осям (иначе куб «расплющится»)
        try:
            self.ax.set_box_aspect((1, 1, 1))
        except AttributeError:
            pass

        self.ax.set_title("Определите ориентацию системы", fontsize=10)

        self.status.config(text="Ваш ответ?", fg="#34495e")
        self.btn_right.config(state="normal")
        self.btn_left.config(state="normal")
        self.canvas.draw()


# ---------- 2D часть ----------
class Part2D(tk.Frame):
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


# ---------- Главное окно ----------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Системы координат — практическое задание")
        self.geometry("1100x760")
        self.configure(bg="#f5f6fa")

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook.Tab", font=("Segoe UI", 11), padding=(16, 8))

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=10)

        nb.add(Part3D(nb), text="  3D  ")
        nb.add(Part2D(nb), text="  2D  ")

        hint = tk.Label(
            self,
            text="Подсказка: правая система — X×Y = Z (правило правой руки); "
            "в левой — знак Z (для 3D) или направление Y (для 2D) зеркалится.",
            font=("Segoe UI", 9),
            bg="#f5f6fa",
            fg="#7f8c8d",
        )
        hint.pack(pady=(0, 8))


if __name__ == "__main__":
    App().mainloop()
