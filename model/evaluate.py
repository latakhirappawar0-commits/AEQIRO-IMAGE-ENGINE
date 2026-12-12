
# ============================================================
# VYREON V0.3 - MODEL EVALUATION SYSTEM
# AEQIRO TECHNOLOGIES
# ============================================================

import os
from PIL import Image
import torch

from networks import Generator, Discriminator


# ============================================================
# CONFIGURATION
# ============================================================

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


# ============================================================
# HEADER
# ============================================================

print("=" * 40)
print(" VYREON V0.3 MODEL EVALUATION")
print("=" * 40)

print("Device:", DEVICE)


# ============================================================
# MODEL INFORMATION
# ============================================================

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

generator.eval()
discriminator.eval()

generator_parameters = sum(
    p.numel() for p in generator.parameters()
)

discriminator_parameters = sum(
    p.numel() for p in discriminator.parameters()
)

print("\nMODEL PARAMETERS")
print("Generator:", f"{generator_parameters:,}")
print("Discriminator:", f"{discriminator_parameters:,}")
print(
    "Total:",
    f"{generator_parameters + discriminator_parameters:,}"
)


# ============================================================
# CHECKPOINT VALIDATION
# ============================================================

print("\nCHECKPOINT VALIDATION")

checkpoint_status = {}

for name, model, path in [
    ("Generator", generator, GENERATOR_PATH),
    ("Discriminator", discriminator, DISCRIMINATOR_PATH)
]:

    if not os.path.isfile(path):
        print(name, "- Not found")
        checkpoint_status[name] = False
        continue

    try:
        state_dict = torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state_dict)

        print(name, "- Valid checkpoint")
        checkpoint_status[name] = True

    except Exception as error:
        print(name, "- Invalid checkpoint")
        print("Reason:", str(error))
        checkpoint_status[name] = False


# ============================================================
# IMAGE OUTPUT VALIDATION
# ============================================================

print("\nIMAGE OUTPUT VALIDATION")

valid_images = 0
invalid_images = 0

if not os.path.isdir(OUTPUT_DIR):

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
                dimensions = image.size
                image_format = image.format
                image_mode = image.mode

                if image_mode != "RGB":
                    raise ValueError(
                        "Expected RGB image format."
                    )

                if dimensions != (32, 32):
                    print(
                        "Note: Image is not an individual "
                        "32x32 model output."
                    )

            print("\nFile:", filename)
            print("Dimensions:", dimensions)
            print("Format:", image_format)
            print("Mode:", image_mode)
            print("Status: Valid")

            valid_images += 1

        except Exception as error:

            print("\nFile:", filename)
            print("Status: Invalid")
            print("Error:", str(error))

            invalid_images += 1


# ============================================================
# EVALUATION SUMMARY
# ============================================================

print("\nEVALUATION SUMMARY")

print(
    "Generator checkpoint:",
    "PASS" if checkpoint_status.get("Generator") else "FAIL"
)

print(
    "Discriminator checkpoint:",
    "PASS" if checkpoint_status.get("Discriminator") else "FAIL"
)

print("Valid images:", valid_images)
print("Invalid images:", invalid_images)

print("\n" + "=" * 40)
print(" VYREON V0.3 EVALUATION COMPLETED")
print("=" * 40)
