
# ============================================================
# VYREON V0.3 - MODEL TEST SYSTEM
# AEQIRO TECHNOLOGIES
# ============================================================

import torch

from config import LATENT_DIM, IMAGE_CHANNELS
from networks import Generator, Discriminator

print("VYREON V0.3 MODEL TEST")
print("--------------------------------")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

# TEST 1: GENERATOR

noise = torch.randn(
    2, LATENT_DIM, 1, 1,
    device=DEVICE
)

generated = generator(noise)

print("Generator output:", tuple(generated.shape))

assert generated.shape == (2, IMAGE_CHANNELS, 32, 32)
assert torch.isfinite(generated).all()

print("Generator test: PASSED")

# TEST 2: DISCRIMINATOR

output = discriminator(generated.detach())

print("Discriminator output:", tuple(output.shape))

assert output.shape == (2, 1, 1, 1)
assert torch.isfinite(output).all()

print("Discriminator test: PASSED")

# TEST 3: GRADIENT FLOW

generator.zero_grad()
discriminator.zero_grad()

test_noise = torch.randn(
    2, LATENT_DIM, 1, 1,
    device=DEVICE
)

test_images = generator(test_noise)
test_output = discriminator(test_images)

loss = test_output.mean()
loss.backward()

assert generator.network[0].weight.grad is not None

print("Gradient flow test: PASSED")

print("--------------------------------")
print("ALL VYREON V0.3 TESTS PASSED")
