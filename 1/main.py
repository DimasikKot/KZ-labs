import tkinter as tk
from tkinter import ttk
import matplotlib

from Frame3D import Frame3D
from Frame2D import Frame2D
from Frame3Dnew import Frame3Dnew

matplotlib.use("TkAgg")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Системы координат")
        self.geometry("1200x800")

        style = ttk.Style(self)
        style.configure("TNotebook.Tab")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=10)

        nb.add(Frame3D(nb), text="3D")
        nb.add(Frame2D(nb), text="2D")
        nb.add(Frame3Dnew(nb), text="3Dnew")


if __name__ == "__main__":
    App().mainloop()
