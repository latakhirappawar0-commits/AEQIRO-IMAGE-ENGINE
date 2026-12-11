
# VYREON MODEL CONFIGURATION
# AEQIRO Technologies

MODEL_NAME = "VYREON"
MODEL_VERSION = "0.1.0"

# Image configuration
IMAGE_SIZE = 32
IMAGE_CHANNELS = 3

# Neural network configuration
LATENT_DIM = 100
FEATURES = 64

# Training configuration
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0002

# Reproducibility
RANDOM_SEED = 42

# Device preference
DEVICE = "cuda"

print("VYREON model configuration loaded.")
