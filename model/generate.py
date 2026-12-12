
# ============================================================
# VYREON V0.3 - IMAGE GENERATION ENGINE
# AEQIRO TECHNOLOGIES
# ============================================================

import os
import torch

from torchvision.utils import save_image

from config import LATENT_DIM
from networks import Generator


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = "/content/drive/MyDrive/VYREON/V0.3"

CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "generator_v03.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

IMAGE_COUNT = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("VYREON V0.3 IMAGE GENERATION")
print("Device:", DEVICE)


# ============================================================
# CHECK GOOGLE DRIVE
# ============================================================

if not os.path.isdir("/content/drive/MyDrive"):
    raise RuntimeError(
        "Google Drive is not mounted. "
        "Mount Drive before running image generation."
    )


# ============================================================
# LOAD GENERATOR CHECKPOINT
# ============================================================

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        "VYREON V0.3 Generator checkpoint not found. "
        "Complete training before generating images."
    )

generator = Generator().to(DEVICE)

state_dict = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

generator.load_state_dict(state_dict)

generator.eval()

print("Generator checkpoint loaded successfully.")


# ============================================================
# GENERATE IMAGES
# ============================================================

with torch.inference_mode():

    noise = torch.randn(
        IMAGE_COUNT,
        LATENT_DIM,
        1,
        1,
        device=DEVICE
    )

    generated_images = generator(noise)

    if not torch.isfinite(generated_images).all():
        raise RuntimeError(
            "Generated images contain invalid numerical values."
        )

    if generated_images.shape[1:] != (3, 32, 32):
        raise RuntimeError(
            "Unexpected image dimensions: "
            f"{tuple(generated_images.shape)}"
        )


# ============================================================
# SAVE GENERATED OUTPUT
# ============================================================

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


# ============================================================
# COMPLETION
# ============================================================

print("Image generation completed!")
print("Images generated:", IMAGE_COUNT)
print("Image dimensions: 32 x 32 RGB")
print("Saved at:", OUTPUT_PATH)

print("VYREON V0.3 inference completed!")
