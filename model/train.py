
# VYREON V0.1 TRAINING ENGINE
# AEQIRO Technologies

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image

from config import (
    LATENT_DIM,
    IMAGE_CHANNELS,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED
)

from networks import (
    Generator,
    Discriminator,
    initialize_weights
)


torch.manual_seed(RANDOM_SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = "/content/drive/MyDrive/VYREON/outputs"
CHECKPOINT_DIR = "/content/drive/MyDrive/VYREON/checkpoints"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Dataset preparation
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

from torch.utils.data import Subset

dataset = Subset(dataset, range(256))

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Initialize our networks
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

print("VYREON training started on:", DEVICE)

for epoch in range(1):

    for batch_index, (real_images, _) in enumerate(loader):

        real_images = real_images.to(DEVICE)
        batch_size = real_images.size(0)

        real_labels = torch.ones(
            batch_size, 1, 1, 1, device=DEVICE
        )

        fake_labels = torch.zeros(
            batch_size, 1, 1, 1, device=DEVICE
        )

        # Train Discriminator
        noise = torch.randn(
            batch_size, LATENT_DIM, 1, 1,
            device=DEVICE
        )

        fake_images = generator(noise)

        optimizer_d.zero_grad()

        real_output = discriminator(real_images)
        fake_output = discriminator(fake_images.detach())

        loss_real = criterion(real_output, real_labels)
        loss_fake = criterion(fake_output, fake_labels)

        loss_d = loss_real + loss_fake
        loss_d.backward()
        optimizer_d.step()

        # Train Generator
        optimizer_g.zero_grad()

        noise = torch.randn(
            batch_size, LATENT_DIM, 1, 1,
            device=DEVICE
        )

        generated_images = generator(noise)
        output = discriminator(generated_images)

        loss_g = criterion(output, real_labels)
        loss_g.backward()
        optimizer_g.step()

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Generator Loss: {loss_g.item():.4f} "
        f"Discriminator Loss: {loss_d.item():.4f}"
    )

    if (epoch + 1) % 5 == 0:

        generator.eval()

        with torch.no_grad():
            sample_noise = torch.randn(
                16, LATENT_DIM, 1, 1,
                device=DEVICE
            )
            samples = generator(sample_noise)

            save_image(
                samples,
                f"outputs/epoch_{epoch+1}.png",
                normalize=True,
                nrow=4
            )

        generator.train()

        torch.save(
            generator.state_dict(),
            f"checkpoints/generator_{epoch+1}.pth"
        )

print("VYREON training completed.")

