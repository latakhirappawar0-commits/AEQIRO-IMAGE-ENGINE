
# ============================================================
# VYREON V0.3 - MODEL EVALUATION SYSTEM
# AEQIRO TECHNOLOGIES
# ============================================================

import os
from PIL import Image
import torch

from networks import Generator, Discriminator

# CONFIGURATION

BASE_DIR = "/content/drive/MyDrive/VYREON/V0.3"

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

GENERATOR_PATH = os.path.join(
    CHECKPOINT_DIR, "generator_v03.pth"
)

DISCRIMINATOR_PATH = os.path.join(
    CHECKPOINT_DIR, "discriminator_v03.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("================================")
print(" VYREON V0.3 MODEL EVALUATION")
print("================================")

# MODEL PARAMETERS

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

generator_parameters = sum(
    p.numel() for p in generator.parameters()
)

discriminator_parameters = sum(
    p.numel() for p in discriminator.parameters()
)

print("\nMODEL PARAMETERS")
print("Generator:", f"{generator_parameters:,}")
print("Discriminator:", f"{discriminator_parameters:,}")

# CHECKPOINT VALIDATION

print("\nCHECKPOINT VALIDATION")

for path in [GENERATOR_PATH, DISCRIMINATOR_PATH]:

    if os.path.exists(path):
        print(os.path.basename(path), "- Found")
    else:
        print(os.path.basename(path), "- Not found")

# IMAGE VALIDATION

print("\nIMAGE OUTPUT VALIDATION")

if not os.path.exists(OUTPUT_DIR):

    print("V0.3 output directory not found.")

else:

    image_files = [
        file for file in os.listdir(OUTPUT_DIR)
        if file.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    ]

    if not image_files:
        print("No generated images found.")

    for filename in sorted(image_files):

        image_path = os.path.join(
            OUTPUT_DIR, filename
        )

        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                print("\nFile:", filename)
                print("Dimensions:", image.size)
                print("Format:", image.format)
                print("Mode:", image.mode)
                print("Status: Valid")

        except Exception as error:
            print("\nFile:", filename)
            print("Status: Invalid")
            print("Error:", error)

print("\n================================")
print(" VYREON V0.3 EVALUATION COMPLETED")
print("================================")
