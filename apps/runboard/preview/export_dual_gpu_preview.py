"""Export the Tk preview canvas for the dual-GPU mock."""
from pathlib import Path
import tkinter as tk
from PIL import ImageGrab
from runboard_preview import RunBoardPreview

root = tk.Tk()
preview = RunBoardPreview(root, "dual_gpu")
root.update()
canvas = preview.canvas
x, y = canvas.winfo_rootx(), canvas.winfo_rooty()
image = ImageGrab.grab((x, y, x + canvas.winfo_width(), y + canvas.winfo_height()))
output = Path(__file__).resolve().parents[3] / "build" / "runboard" / "dual-gpu-preview.png"
output.parent.mkdir(parents=True, exist_ok=True)
image.save(output)
root.destroy()
print(output)
