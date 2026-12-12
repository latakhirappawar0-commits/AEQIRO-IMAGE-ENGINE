
# ============================================================
# VYREON V0.3 - MODEL EVALUATION SYSTEM
# AEQIRO TECHNOLOGIES
# ============================================================

import os
from PIL import Image
import torch

from networks import Generator, Discriminator

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

OUTPUT_DIR = "/content/drive/MyDrive/VYREON/outputs"

print("================================")
print(" VYREON MODEL EVALUATION")
print("================================")

# ------------------------------------------------------------
# 2. MODEL PARAMETER COUNT
# ------------------------------------------------------------

generator = Generator()
discriminator = Discriminator()

generator_parameters = sum(
    p.numel() for p in generator.parameters()
)

discriminator_parameters = sum(
    p.numel() for p in discriminator.parameters()
)

print("\nMODEL PARAMETERS")

print("Generator:", f"{generator_parameters:,}")
print("Discriminator:", f"{discriminator_parameters:,}")

# ------------------------------------------------------------
# 3. IMAGE OUTPUT VALIDATION
# ------------------------------------------------------------

print("\nIMAGE EVALUATION")

if not os.path.exists(OUTPUT_DIR):

    print("Output directory not found.")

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
            OUTPUT_DIR,
            filename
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

# ------------------------------------------------------------
# 4. EVALUATION COMPLETED
# ------------------------------------------------------------

print("\n================================")
print(" VYREON EVALUATION COMPLETED")
print("================================")

