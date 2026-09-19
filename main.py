import random
import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def random_rotation_3d():
    u1, u2, u3 = np.random.rand(3)
    q = np.array(
        [
            np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
            np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
            np.sqrt(u1) * np.sin(2 * np.pi * u3),
            np.sqrt(u1) * np.cos(2 * np.pi * u3),
        ]
    )
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Part3D(tk.Frame):
    COLORS = {"X": "#e74c3c", "Y": "#27ae60", "Z": "#2980b9"}

    def __init__(self, master):
        super().__init__(master, bg="#f5f6fa")
        self.is_right = True
        self.rotation = np.eye(3)
        self.answered = False
        self.v_local = {}  # направления осей в базовой системе
        self.cam_local = np.array([0.0, 0.0, 1.0])

        self._build_ui()
        self.new_round()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        header = tk.Label(
            self,
            text="Часть 1. Трёхмерная система координат",
            font=("Segoe UI", 14, "bold"),
            bg="#f5f6fa",
            fg="#2c3e50",
        )
        header.pack(pady=(10, 5))

        self.fig = Figure(figsize=(5, 5), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")

        try:
            self.ax.computed_zorder = False
        except AttributeError:
            pass

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(pady=5)

        # >>> Реакция на вращение мышью.
        # Событие срабатывает при отпускании кнопки — именно тогда
        # elev/azim уже пересчитаны matplotlib'ом.
        self.canvas.mpl_connect("button_release_event", self._on_mouse_release)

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

    # ------------------------------------------------------- реакция на мышь
    def _on_mouse_release(self, event):
        # Срабатывает и после ответа на вопрос — просто перерисовываем сцену,
        # ничего в состоянии раунда не меняем.
        self._render()

    # ------------------------------------------------------------ геометрия
    def _camera_dir_local(self):
        elev = np.radians(self.ax.elev)
        azim = np.radians(self.ax.azim)
        cam_world = np.array(
            [
                np.cos(elev) * np.cos(azim),
                np.cos(elev) * np.sin(azim),
                np.sin(elev),
            ]
        )
        return self.rotation.T @ cam_world

    def _occluded_by(self, p_local, plane):
        n = plane["n"]
        s = plane["s"]
        d = self.cam_local

        if p_local[n] * d[n] >= 0:
            return False
        if abs(d[n]) < 1e-9:
            return False

        u = -p_local[n] / d[n]
        if u <= 0:
            return False
        q = p_local + u * d

        for i in range(3):
            if i != n and abs(q[i]) > s:
                return False
        return True

    # -------------------------------------------------------------- раунд
    def new_round(self):
        self.answered = False
        self.is_right = random.choice([True, False])
        self.rotation = random_rotation_3d()

        v = {
            "X": np.array([1.0, 0.0, 0.0]),
            "Y": np.array([0.0, 1.0, 0.0]),
            "Z": np.array([0.0, 0.0, 1.0]),
        }
        if not self.is_right:
            v["Z"] = -v["Z"]
        self.v_local = v

        self.status.config(text="Ваш ответ?", fg="#34495e")
        self.btn_right.config(state="normal")
        self.btn_left.config(state="normal")

        self._render()

    # -------------------------------------------------------------- рендер
    def _render(self):
        # Обновляем направление камеры на каждом рендере —
        # в этом и состоит реакция на вращение мышью.
        self.cam_local = self._camera_dir_local()

        self.ax.clear()
        try:
            self.ax.computed_zorder = False
        except AttributeError:
            pass

        s = 0.85
        planes = [
            {"n": 2, "tint": "#fff350", "s": s},  # XY
            # {"n": 0, "tint": "#ff9ff3", "s": s}, # YZ
            # {"n": 1, "tint": "#7bed9f", "s": s}, # ZX
        ]

        for plane in planes:
            self._draw_plane(plane)
        for name, v in self.v_local.items():
            self._draw_axis(name, v, planes)

        self.ax.set_xlim(-1.5, 1.5)
        self.ax.set_ylim(-1.5, 1.5)
        self.ax.set_zlim(-1.5, 1.5)
        self.ax.set_axis_off()
        try:
            self.ax.set_box_aspect((1, 1, 1))
        except AttributeError:
            pass
        self.ax.set_title("Определите ориентацию системы", fontsize=10)

        self.canvas.draw_idle()

    def _draw_plane(self, plane):
        s, n = plane["s"], plane["n"]
        if n == 0:
            corners = [(0, -s, -s), (0, s, -s), (0, s, s), (0, -s, s)]
        elif n == 1:
            corners = [(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s)]
        else:
            corners = [(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)]

        rotated = [self.rotation @ np.asarray(c, dtype=float) for c in corners]
        poly = Poly3DCollection(
            [rotated],
            facecolor=plane["tint"],
            edgecolor=plane["tint"],
            alpha=0.5,
            linewidths=0.3,
            zorder=1,
        )
        self.ax.add_collection3d(poly)

    def _draw_axis(self, name, v_local, planes, n_samples=40):
        R = self.rotation
        base_rgb = np.array(to_rgb(self.COLORS[name]))

        ts = np.linspace(0.0, 1.0, n_samples + 1)
        pts_world = np.array([R @ (t * v_local) for t in ts])

        seg_colors = []
        for i in range(n_samples):
            t_mid = 0.5 * (ts[i] + ts[i + 1])
            p_local = t_mid * v_local
            color = base_rgb.copy()
            for plane in planes:
                if self._occluded_by(p_local, plane):
                    tint = np.array(to_rgb(plane["tint"]))
                    color = 0.55 * color + 0.45 * tint
            seg_colors.append(color)

        segments = [[pts_world[i], pts_world[i + 1]] for i in range(n_samples)]
        lc = Line3DCollection(segments, colors=seg_colors, linewidth=3, zorder=10)
        self.ax.add_collection3d(lc)

        tip = R @ v_local
        tail = R @ (0.85 * v_local)
        self.ax.quiver(
            tail[0],
            tail[1],
            tail[2],
            (tip - tail)[0],
            (tip - tail)[1],
            (tip - tail)[2],
            color=seg_colors[-1],
            arrow_length_ratio=0.7,
            linewidth=3,
            zorder=10,
        )

        lp = R @ (1.18 * v_local)
        self.ax.text(
            lp[0],
            lp[1],
            lp[2],
            name,
            color=self.COLORS[name],
            fontsize=14,
            fontweight="bold",
            zorder=11,
        )

    # -------------------------------------------------------------- логика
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
