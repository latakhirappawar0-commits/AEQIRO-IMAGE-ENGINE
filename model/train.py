
# VYREON V0.3 TRAINING ENGINE
# AEQIRO Technologies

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
    RANDOM_SEED
)

from networks import Generator, Discriminator, initialize_weights


# -----------------------------
# CONFIGURATION
# -----------------------------

torch.manual_seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = "/content/data"
BASE_DIR = "/content/drive/MyDrive/VYREON/V0.3"

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

TOTAL_EPOCHS = 5
MAX_SAMPLES = 256

print("VYREON V0.3 TRAINING")
print("Device:", DEVICE)


# -----------------------------
# DATASET
# -----------------------------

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

dataset = Subset(dataset, range(MAX_SAMPLES))

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

print("Dataset samples:", len(dataset))
print("Training batches:", len(loader))


# -----------------------------
# MODEL INITIALIZATION
# -----------------------------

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


# -----------------------------
# TRAINING
# -----------------------------

for epoch in range(TOTAL_EPOCHS):

    generator.train()
    discriminator.train()

    total_g_loss = 0
    total_d_loss = 0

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

        # Train discriminator
        optimizer_d.zero_grad()

        real_output = discriminator(real_images)
        real_loss = criterion(real_output, real_labels)

        noise = torch.randn(
            current_batch,
            LATENT_DIM, 1, 1,
            device=DEVICE
        )

        fake_images = generator(noise)

        fake_output = discriminator(fake_images.detach())
        fake_loss = criterion(fake_output, fake_labels)

        d_loss = real_loss + fake_loss

        d_loss.backward()
        optimizer_d.step()

        # Train generator
        optimizer_g.zero_grad()

        generated_output = discriminator(fake_images)
        g_loss = criterion(generated_output, real_labels)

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

    # Save preview
    generator.eval()

    with torch.no_grad():
        preview_noise = torch.randn(
            16, LATENT_DIM, 1, 1,
            device=DEVICE
        )
        preview_images = generator(preview_noise)

        save_image(
            preview_images,
            os.path.join(
                OUTPUT_DIR,
                f"epoch_{epoch + 1}.png"
            ),
            normalize=True,
            nrow=4
        )

    # Save V0.3 checkpoints
    torch.save(
        generator.state_dict(),
        os.path.join(CHECKPOINT_DIR, "generator_v03.pth")
    )

    torch.save(
        discriminator.state_dict(),
        os.path.join(CHECKPOINT_DIR, "discriminator_v03.pth")
    )

print("VYREON V0.3 training completed.")
print("Generator checkpoint saved.")
