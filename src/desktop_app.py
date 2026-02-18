"""
Tkinter desktop application for handwritten digit recognition.

Features:
- Canvas for drawing digits
- Upload image for recognition
- Real-time webcam digit recognition
- Displays predicted digit and confidence
"""

from __future__ import annotations

import threading
from io import BytesIO
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from PIL.ImageTk import PhotoImage
from tkinter import (
    BOTH,
    BOTTOM,
    Button,
    Canvas,
    Frame,
    Label,
    LEFT,
    RIGHT,
    TOP,
    filedialog,
    Tk,
)

from . import inference


CANVAS_SIZE = 280  # Canvas is 10x the MNIST resolution for nicer drawing
BRUSH_SIZE = 12
BRUSH_COLOR = "white"
BACKGROUND_COLOR = "black"


class DigitApp:
    def __init__(self, master: Tk) -> None:
        self.master = master
        master.title("Handwritten Digit Recognition")

        self.canvas = Canvas(master, width=CANVAS_SIZE, height=CANVAS_SIZE, bg=BACKGROUND_COLOR)
        self.canvas.pack(side=LEFT, fill=BOTH, expand=True, padx=10, pady=10)

        self.canvas.bind("<B1-Motion>", self._draw)
        self.canvas.bind("<Button-1>", self._draw)

        control_frame = Frame(master)
        control_frame.pack(side=RIGHT, fill=BOTH, expand=False, padx=10, pady=10)

        self.prediction_label = Label(control_frame, text="Draw a digit (0-9)", font=("Arial", 16))
        self.prediction_label.pack(side=TOP, pady=10)

        self.confidence_label = Label(control_frame, text="", font=("Arial", 12))
        self.confidence_label.pack(side=TOP, pady=5)

        Button(control_frame, text="Predict (Canvas)", command=self.predict_canvas).pack(side=TOP, pady=5)
        Button(control_frame, text="Clear Canvas", command=self.clear_canvas).pack(side=TOP, pady=5)
        Button(control_frame, text="Upload Image", command=self.upload_image).pack(side=TOP, pady=5)

        self.webcam_button = Button(control_frame, text="Start Webcam", command=self.toggle_webcam)
        self.webcam_button.pack(side=TOP, pady=5)

        self.webcam_label = Label(control_frame)
        self.webcam_label.pack(side=BOTTOM, pady=10)

        self._last_x: Optional[int] = None
        self._last_y: Optional[int] = None

        self._webcam_running = False
        self._webcam_thread: Optional[threading.Thread] = None

    # Drawing utilities

    def _draw(self, event) -> None:
        if self._last_x is None:
            self._last_x, self._last_y = event.x, event.y
        self.canvas.create_line(
            self._last_x,
            self._last_y,
            event.x,
            event.y,
            width=BRUSH_SIZE,
            fill=BRUSH_COLOR,
            capstyle="round",
            smooth=True,
            splinesteps=36,
        )
        self._last_x, self._last_y = event.x, event.y

    def clear_canvas(self) -> None:
        self.canvas.delete("all")
        self._last_x = None
        self._last_y = None
        self.prediction_label.config(text="Draw a digit (0-9)")
        self.confidence_label.config(text="")

    # Prediction utilities

    def _get_canvas_image(self) -> np.ndarray:
        """Capture the Tkinter canvas content as a BGR numpy array."""
        self.canvas.update()
        postscript_data = self.canvas.postscript(colormode="color")
        img = Image.open(BytesIO(postscript_data.encode("utf-8")))
        img = img.convert("L")
        img = ImageOps.invert(img)
        img = img.resize((CANVAS_SIZE, CANVAS_SIZE), Image.LANCZOS)
        img_np = np.array(img)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        return img_bgr

    def predict_canvas(self) -> None:
        img_bgr = self._get_canvas_image()
        digit, confidence, _ = inference.predict_digit_from_image_array(img_bgr, source="canvas")
        self.prediction_label.config(text=f"Predicted digit: {digit}")
        self.confidence_label.config(text=f"Confidence: {confidence * 100:.2f}%")

    def upload_image(self) -> None:
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp"), ("All files", "*.*")]
        )
        if not file_path:
            return
        img_bgr = cv2.imread(file_path)
        if img_bgr is None:
            self.prediction_label.config(text="Failed to load image.")
            self.confidence_label.config(text="")
            return
        digit, confidence, _ = inference.predict_digit_from_image_array(img_bgr, source="upload")
        self.prediction_label.config(text=f"Predicted digit: {digit}")
        self.confidence_label.config(text=f"Confidence: {confidence * 100:.2f}%")

    # Webcam utilities

    def toggle_webcam(self) -> None:
        if self._webcam_running:
            self._webcam_running = False
            self.webcam_button.config(text="Start Webcam")
        else:
            self._webcam_running = True
            self.webcam_button.config(text="Stop Webcam")
            self._webcam_thread = threading.Thread(target=self._webcam_loop, daemon=True)
            self._webcam_thread.start()

    def _webcam_loop(self) -> None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.prediction_label.config(text="Webcam not accessible.")
            self._webcam_running = False
            return

        while self._webcam_running:
            ret, frame = cap.read()
            if not ret:
                break

            # Define a central square ROI for digit capture
            h, w, _ = frame.shape
            size = min(h, w) // 2
            x1 = w // 2 - size // 2
            y1 = h // 2 - size // 2
            x2 = x1 + size
            y2 = y1 + size
            roi = frame[y1:y2, x1:x2]

            try:
                digit, confidence, _ = inference.predict_digit_from_image_array(roi, source="webcam")
                self.prediction_label.config(text=f"Webcam digit: {digit}")
                self.confidence_label.config(text=f"Confidence: {confidence * 100:.2f}%")
            except Exception:
                # Prediction may fail if model is not trained yet
                self.prediction_label.config(text="Train the model first (see README).")

            # Show webcam frame with marking rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Convert BGR frame to RGB for Tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((320, 240), Image.LANCZOS)
            photo = PhotoImage(image=img)

            # Keep a reference to avoid garbage collection
            self.webcam_label.imgtk = photo
            self.webcam_label.configure(image=photo)

        cap.release()


def main() -> None:
    root = Tk()
    app = DigitApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

