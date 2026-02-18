Handwritten Digit Recognition System
====================================

This project implements a complete handwritten digit recognition system using deep learning (TensorFlow/Keras) with:
- A CNN-based model (with optional pretrained backbones like VGG16/ResNet)
- Training and evaluation on MNIST (and hooks for other datasets)
- A Tkinter desktop GUI for drawing/uploading digits
- Real-time recognition via webcam
- SQLite database logging of predictions

Basic Usage
-----------

1. Create a virtual environment and install dependencies:

   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt

2. Train the CNN on MNIST and save the model:

   python -m src.train

3. (Optional) Evaluate the model:

   python -m src.evaluate

4. Run the desktop GUI:

   python -m src.desktop_app

The trained model and database files will be stored in the `artifacts` directory (created automatically on first run).

