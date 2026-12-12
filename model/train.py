
# ============================================================
# VYREON V0.2 TRAINING ENGINE
# AEQIRO TECHNOLOGIES
# Original randomly initialized GAN
# ============================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from torchvision.utils import save_image
from torch.utils.data import DataLoader, Subset

from config import (
    LATENT_DIM,
    IMAGE_CHANNELS,
    BATCH_SIZE,
    LEARNING_RATE,
    RANDOM_SEED
)

from networks import (
    Generator,
    Discriminator,
    initialize_weights
)

# ------------------------------------------------------------
# 1. REPRODUCIBILITY AND DEVICE
# ------------------------------------------------------------

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("VYREON device:", DEVICE)

# ------------------------------------------------------------
# 2. GOOGLE DRIVE STORAGE
# ------------------------------------------------------------

OUTPUT_DIR = "/content/drive/MyDrive/VYREON/outputs"
CHECKPOINT_DIR = "/content/drive/MyDrive/VYREON/checkpoints"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

RESUME_PATH = os.path.join(
    CHECKPOINT_DIR,
    "training_state.pth"
)

# ------------------------------------------------------------
# 3. DATASET PREPARATION
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

dataset = torchvision.datasets.CIFAR10(
    root="/content/vyreon/data",
    train=True,
    download=True,
    transform=transform
)

# Initial small training dataset
dataset = Subset(dataset, range(256))

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Dataset samples:", len(dataset))
print("Training batches:", len(loader))

# ------------------------------------------------------------
# 4. MODEL INITIALIZATION
# ------------------------------------------------------------

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

generator.apply(initialize_weights)
discriminator.apply(initialize_weights)

# ------------------------------------------------------------
# 5. LOSS AND OPTIMIZERS
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# 6. TRAINING CONFIGURATION
# ------------------------------------------------------------

TOTAL_EPOCHS = 5
START_EPOCH = 0

# ------------------------------------------------------------
# 7. AUTOMATIC CHECKPOINT RESUME
# ------------------------------------------------------------

if os.path.exists(RESUME_PATH):

    checkpoint = torch.load(
        RESUME_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])

    optimizer_g.load_state_dict(checkpoint["optimizer_g"])
    optimizer_d.load_state_dict(checkpoint["optimizer_d"])

    START_EPOCH = checkpoint["epoch"]

    print("Checkpoint restored!")
    print("Resuming after epoch:", START_EPOCH)

else:
    print("Starting fresh training!")

print("Total target epochs:", TOTAL_EPOCHS)

# ------------------------------------------------------------
# 8. TRAINING LOOP
# ------------------------------------------------------------

for epoch in range(START_EPOCH, TOTAL_EPOCHS):

    generator.train()
    discriminator.train()

    total_g_loss = 0.0
    total_d_loss = 0.0

    for batch_index, (real_images, _) in enumerate(loader):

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

        # ------------------------------
        # TRAIN DISCRIMINATOR
        # ------------------------------

        noise = torch.randn(
            current_batch,
            LATENT_DIM,
            1,
            1,
            device=DEVICE
        )

        fake_images = generator(noise)

        optimizer_d.zero_grad(set_to_none=True)

        real_output = discriminator(real_images)
        fake_output = discriminator(fake_images.detach())

        loss_real = criterion(real_output, real_labels)
        loss_fake = criterion(fake_output, fake_labels)

        loss_d = loss_real + loss_fake

        loss_d.backward()
        optimizer_d.step()

        # ------------------------------
        # TRAIN GENERATOR
        # ------------------------------

        optimizer_g.zero_grad(set_to_none=True)

        noise = torch.randn(
            current_batch,
            LATENT_DIM,
            1,
            1,
            device=DEVICE
        )

        generated_images = generator(noise)
        output = discriminator(generated_images)

        loss_g = criterion(output, real_labels)

        loss_g.backward()
        optimizer_g.step()

        total_g_loss += loss_g.item()
        total_d_loss += loss_d.item()

    average_g_loss = total_g_loss / len(loader)
    average_d_loss = total_d_loss / len(loader)

    print(
        f"Epoch [{epoch + 1}/{TOTAL_EPOCHS}] "
        f"Generator Loss: {average_g_loss:.4f} "
        f"Discriminator Loss: {average_d_loss:.4f}"
    )

    # --------------------------------------------------------
    # 9. SAVE GENERATED IMAGE PREVIEW
    # --------------------------------------------------------

    generator.eval()

    with torch.no_grad():

        sample_noise = torch.randn(
            16,
            LATENT_DIM,
            1,
            1,
            device=DEVICE
        )

        samples = generator(sample_noise)

        save_image(
            samples,
            os.path.join(
                OUTPUT_DIR,
                f"epoch_{epoch + 1}.png"
            ),
            normalize=True,
            nrow=4
        )

    # --------------------------------------------------------
    # 10. SAVE INDIVIDUAL MODEL CHECKPOINTS
    # --------------------------------------------------------

    torch.save(
        generator.state_dict(),
        os.path.join(
            CHECKPOINT_DIR,
            f"generator_{epoch + 1}.pth"
        )
    )

    torch.save(
        discriminator.state_dict(),
        os.path.join(
            CHECKPOINT_DIR,
            f"discriminator_{epoch + 1}.pth"
        )
    )

    # --------------------------------------------------------
    # 11. SAVE COMPLETE TRAINING STATE
    # --------------------------------------------------------

    torch.save(
        {
            "epoch": epoch + 1,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict()
        },
        RESUME_PATH
    )

    print("Training state saved!")

# ------------------------------------------------------------
# 12. TRAINING COMPLETED
# ------------------------------------------------------------

print("VYREON V0.2 training completed!")
print("Generated images:", OUTPUT_DIR)
print("Model checkpoints:", CHECKPOINT_DIR)
print("Resume checkpoint:", RESUME_PATH)
