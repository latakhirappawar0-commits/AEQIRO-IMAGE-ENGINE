
# ============================================================
# VYREON V0.3 - IMAGE GENERATION ENGINE
# AEQIRO TECHNOLOGIES
# ============================================================

import os
import torch

from torchvision.utils import save_image

from config import LATENT_DIM
from networks import Generator

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = (
    "/content/drive/MyDrive/VYREON/V0.3/checkpoints/"
    "generator_v03.pth"
)

OUTPUT_DIR = (
    "/content/drive/MyDrive/VYREON/V0.3/outputs"
)

IMAGE_COUNT = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("VYREON V0.3 Generator")
print("Device:", DEVICE)

# ------------------------------------------------------------
# 2. LOAD GENERATOR
# ------------------------------------------------------------

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        "VYREON V0.3 checkpoint not found. "
        "Train and save the V0.3 Generator first."
    )

generator = Generator().to(DEVICE)

state_dict = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

generator.load_state_dict(state_dict)

generator.eval()

print("Generator checkpoint loaded!")

# ------------------------------------------------------------
# 3. GENERATE IMAGES
# ------------------------------------------------------------

with torch.no_grad():

    noise = torch.randn(
        IMAGE_COUNT,
        LATENT_DIM,
        1,
        1,
        device=DEVICE
    )

    generated_images = generator(noise)

# ------------------------------------------------------------
# 4. SAVE OUTPUT
# ------------------------------------------------------------

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "vyreon_generated.png"
)

save_image(
    generated_images,
    OUTPUT_PATH,
    normalize=True,
    nrow=4
)

print("Image generation completed!")
print("Images generated:", IMAGE_COUNT)
print("Saved at:", OUTPUT_PATH)

# ------------------------------------------------------------
# 5. COMPLETION
# ------------------------------------------------------------

print("VYREON V0.3 inference completed!")
