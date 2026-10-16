"""
загрузить цветное (RGB) изображение I в формате без потери информации, например, bmp, png или
tiff, и показать его на экране;
tkinter
"""

import tkinter as tk
from tkinter import filedialog

# from tkinter import messagebox
from PIL import Image, ImageTk


def open_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.bmp;*.png;*.tiff")]
    )
    if file_path:
        image = Image.open(file_path)
        image = ImageTk.PhotoImage(image)
        # Image — открытие и обработка изображений.
        # ImageTk — преобразование изображения Pillow в объект, который можно отображать в Tkinter.

        label.config(image=image)  # Отображение изображения
        label.image = image  # type: ignore
        # Сохраняем ссылку на объект Python
        label.pack()  # Размещает label в окне с помощью менеджера геометрии pack().


root = tk.Tk()  # Создание окна
root.title("Image Viewer")

label = tk.Label(root)  # Создаёт виджет Label внутри главного окна root.
label.pack()

open_button = tk.Button(
    root, text="Open Image", command=open_image
)  # Создаёт виджет Button внутри главного окна root.
open_button.pack()

root.mainloop()
