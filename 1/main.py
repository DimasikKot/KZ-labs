import tkinter as tk
from tkinter import ttk
import matplotlib

from Frame2D import Frame2D
from Frame3D import Frame3D

matplotlib.use("TkAgg")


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

        nb.add(Frame3D(nb), text="  3D  ")
        nb.add(Frame2D(nb), text="  2D  ")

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
