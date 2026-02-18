import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Directories for artifacts
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
MODELS_DIR = os.path.join(ARTIFACTS_DIR, "models")
LOGS_DIR = os.path.join(ARTIFACTS_DIR, "logs")
DB_PATH = os.path.join(ARTIFACTS_DIR, "digit_recognition.db")

# Default model filenames
DEFAULT_CNN_MODEL_PATH = os.path.join(MODELS_DIR, "cnn_mnist.h5")
DEFAULT_RESNET_MODEL_PATH = os.path.join(MODELS_DIR, "resnet_mnist.h5")
DEFAULT_VGG_MODEL_PATH = os.path.join(MODELS_DIR, "vgg16_mnist.h5")

# Image properties for MNIST-like digits
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_CHANNELS = 1
NUM_CLASSES = 10


def ensure_directories() -> None:
    """Create directories for artifacts if they do not exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)


# Ensure directories are created on import
ensure_directories()

