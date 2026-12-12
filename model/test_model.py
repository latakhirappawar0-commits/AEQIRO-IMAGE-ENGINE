
# ============================================================
# VYREON V0.3 - MODEL TEST SYSTEM
# AEQIRO TECHNOLOGIES
# ============================================================

import torch

from config import LATENT_DIM, IMAGE_CHANNELS
from networks import Generator, Discriminator


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 2
IMAGE_SIZE = 32

print("=" * 40)
print(" VYREON V0.3 MODEL TEST")
print("=" * 40)

print("Device:", DEVICE)


# ============================================================
# INITIALIZE MODELS
# ============================================================

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)


# ============================================================
# TEST 1: GENERATOR
# ============================================================

print("\nTEST 1: GENERATOR")

noise = torch.randn(
    BATCH_SIZE,
    LATENT_DIM,
    1,
    1,
    device=DEVICE
)

generated = generator(noise)

print("Generator output:", tuple(generated.shape))

assert generated.shape == (
    BATCH_SIZE,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    IMAGE_SIZE
)

assert torch.isfinite(generated).all()

assert generated.min().item() >= -1.0
assert generated.max().item() <= 1.0

print("Generator test: PASSED")


# ============================================================
# TEST 2: DISCRIMINATOR
# ============================================================

print("\nTEST 2: DISCRIMINATOR")

output = discriminator(generated.detach())

print("Discriminator output:", tuple(output.shape))

assert output.shape == (BATCH_SIZE, 1, 1, 1)

assert torch.isfinite(output).all()

print("Discriminator test: PASSED")


# ============================================================
# TEST 3: GRADIENT FLOW
# ============================================================

print("\nTEST 3: GRADIENT FLOW")

generator.zero_grad()
discriminator.zero_grad()

test_noise = torch.randn(
    BATCH_SIZE,
    LATENT_DIM,
    1,
    1,
    device=DEVICE
)

test_images = generator(test_noise)

test_output = discriminator(test_images)

loss = test_output.mean()

loss.backward()

generator_gradient = any(
    parameter.grad is not None
    for parameter in generator.parameters()
)

discriminator_gradient = any(
    parameter.grad is not None
    for parameter in discriminator.parameters()
)

assert generator_gradient
assert discriminator_gradient

print("Generator gradients: PASSED")
print("Discriminator gradients: PASSED")


# ============================================================
# TEST 4: EVALUATION MODE
# ============================================================

print("\nTEST 4: EVALUATION MODE")

generator.eval()
discriminator.eval()

with torch.inference_mode():

    test_noise = torch.randn(
        1,
        LATENT_DIM,
        1,
        1,
        device=DEVICE
    )

    test_image = generator(test_noise)
    test_score = discriminator(test_image)

assert test_image.shape == (
    1,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    IMAGE_SIZE
)

assert test_score.shape == (1, 1, 1, 1)

assert torch.isfinite(test_image).all()
assert torch.isfinite(test_score).all()

print("Evaluation mode test: PASSED")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 40)
print("ALL VYREON V0.3 TESTS PASSED")
print("=" * 40)
