
# ============================================================
# VYREON V0.3 - TRAINING ENGINE
# AEQIRO TECHNOLOGIES
# ============================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image

from config import (
    LATENT_DIM,
    IMAGE_CHANNELS,
    BATCH_SIZE,
    LEARNING_RATE,
    RANDOM_SEED,
    EPOCHS
)

from networks import (
    Generator,
    Discriminator,
    initialize_weights
)


# ============================================================
# CONFIGURATION
# ============================================================

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_DIR = "/content/data"
BASE_DIR = "/content/drive/MyDrive/VYREON/V0.3"

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TOTAL_EPOCHS = EPOCHS
MAX_SAMPLES = 256

# Verify Google Drive is mounted.
if not os.path.isdir("/content/drive/MyDrive"):
    raise RuntimeError(
        "Google Drive is not mounted. "
        "Mount Drive in Google Colab before training."
    )

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

RESUME_PATH = os.path.join(
    CHECKPOINT_DIR,
    "training_state_v03.pth"
)

GENERATOR_PATH = os.path.join(
    CHECKPOINT_DIR,
    "generator_v03.pth"
)

DISCRIMINATOR_PATH = os.path.join(
    CHECKPOINT_DIR,
    "discriminator_v03.pth"
)

print("VYREON V0.3 TRAINING")
print("Device:", DEVICE)
print("Target epochs:", TOTAL_EPOCHS)


# ============================================================
# SAFE CHECKPOINT SAVING
# ============================================================

def safe_save(data, path):

    temporary_path = path + ".tmp"

    torch.save(data, temporary_path)

    os.replace(temporary_path, path)


# ============================================================
# DATASET
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),

    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

dataset = torchvision.datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform
)

dataset = Subset(
    dataset,
    range(MAX_SAMPLES)
)

loader_generator = torch.Generator()
loader_generator.manual_seed(RANDOM_SEED)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=loader_generator
)

print("Dataset samples:", len(dataset))
print("Training batches:", len(loader))


# ============================================================
# MODEL INITIALIZATION
# ============================================================

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

generator.apply(initialize_weights)
discriminator.apply(initialize_weights)

criterion = nn.BCEWithLogitsLoss()

optimizer_g = optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

optimizer_d = optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)


# ============================================================
# RESUME TRAINING
# ============================================================

START_EPOCH = 0

if os.path.exists(RESUME_PATH):

    print("Previous V0.3 checkpoint found.")

    checkpoint = torch.load(
        RESUME_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    required_keys = [
        "epoch",
        "generator",
        "discriminator",
        "optimizer_g",
        "optimizer_d"
    ]

    if not all(key in checkpoint for key in required_keys):
        raise ValueError("Invalid V0.3 training checkpoint.")

    saved_epoch = checkpoint["epoch"]

    if (
        not isinstance(saved_epoch, int)
        or saved_epoch < 0
        or saved_epoch > TOTAL_EPOCHS
    ):
        raise ValueError("Invalid checkpoint epoch.")

    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])

    optimizer_g.load_state_dict(checkpoint["optimizer_g"])
    optimizer_d.load_state_dict(checkpoint["optimizer_d"])

    START_EPOCH = saved_epoch

    print("Resuming from epoch:", START_EPOCH + 1)

else:

    print("Starting fresh V0.3 training.")


# ============================================================
# TRAINING
# ============================================================

if START_EPOCH >= TOTAL_EPOCHS:

    print("All configured epochs are already completed.")

else:

    for epoch in range(START_EPOCH, TOTAL_EPOCHS):

        generator.train()
        discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0

        for real_images, _ in loader:

            real_images = real_images.to(DEVICE)

            current_batch = real_images.size(0)

            real_labels = torch.ones(
                current_batch, 1, 1, 1,
                device=DEVICE
            )

            fake_labels = torch.zeros(
                current_batch, 1, 1, 1,
                device=DEVICE
            )

            # ------------------------------------------------
            # TRAIN DISCRIMINATOR
            # ------------------------------------------------

            optimizer_d.zero_grad()

            real_output = discriminator(real_images)

            real_loss = criterion(
                real_output,
                real_labels
            )

            noise = torch.randn(
                current_batch,
                LATENT_DIM,
                1,
                1,
                device=DEVICE
            )

            fake_images = generator(noise)

            fake_output = discriminator(
                fake_images.detach()
            )

            fake_loss = criterion(
                fake_output,
                fake_labels
            )

            d_loss = real_loss + fake_loss

            d_loss.backward()
            optimizer_d.step()

            # ------------------------------------------------
            # TRAIN GENERATOR
            # ------------------------------------------------

            optimizer_g.zero_grad()

            generated_output = discriminator(fake_images)

            g_loss = criterion(
                generated_output,
                real_labels
            )

            g_loss.backward()
            optimizer_g.step()

            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()

        average_g = total_g_loss / len(loader)
        average_d = total_d_loss / len(loader)

        print(
            f"Epoch [{epoch + 1}/{TOTAL_EPOCHS}] "
            f"Generator Loss: {average_g:.4f} "
            f"Discriminator Loss: {average_d:.4f}"
        )

        # ----------------------------------------------------
        # SAVE GENERATED PREVIEW
        # ----------------------------------------------------

        generator.eval()

        with torch.no_grad():

            preview_noise = torch.randn(
                16,
                LATENT_DIM,
                1,
                1,
                device=DEVICE
            )

            preview_images = generator(preview_noise)

            preview_path = os.path.join(
                OUTPUT_DIR,
                f"epoch_{epoch + 1}.png"
            )

            save_image(
                preview_images,
                preview_path,
                normalize=True,
                nrow=4
            )

        # ----------------------------------------------------
        # SAVE MODEL WEIGHTS
        # ----------------------------------------------------

        safe_save(
            generator.state_dict(),
            GENERATOR_PATH
        )

        safe_save(
            discriminator.state_dict(),
            DISCRIMINATOR_PATH
        )

        # ----------------------------------------------------
        # SAVE COMPLETE TRAINING STATE
        # ----------------------------------------------------

        safe_save(
            {
                "epoch": epoch + 1,
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "optimizer_g": optimizer_g.state_dict(),
                "optimizer_d": optimizer_d.state_dict()
            },
            RESUME_PATH
        )

        print("V0.3 checkpoint saved successfully.")


# ============================================================
# COMPLETION
# ============================================================

print("VYREON V0.3 TRAINING PROCESS FINISHED.")
