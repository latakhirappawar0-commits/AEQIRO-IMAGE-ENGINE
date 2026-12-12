
# VYREON V0.3
### AEQIRO Technologies

## About
VYREON is an original AI image-generation research project developed by AEQIRO Technologies.

## Model Architecture
- Model type: DCGAN-style Generative Adversarial Network
- Generator: Transposed convolution layers
- Discriminator: Convolution layers with spectral normalization
- Weight initialization: Random initialization
- Image resolution: 32 × 32
- Image channels: 3 (RGB)
- Latent dimension: 100

## Training Configuration
- Dataset: CIFAR-10
- Initial training subset: 256 samples
- Batch size: 32
- Epochs: 5
- Optimizer: Adam
- Loss: Binary Cross Entropy with Logits
- Learning rate: 0.0002

## Checkpoints
- generator_v03.pth
- discriminator_v03.pth
- training_state_v03.pth

## Generation
The current model generates images from random noise.
Text-to-image generation is not supported yet.

## Current Status
V0.3 architecture and training pipeline prepared.
Training and image-quality evaluation are pending.

## Future Development
- Improve image quality
- Expand training data
- Develop text conditioning
- Optimize inference
- Build frontend integration

## Ownership
Developed by AEQIRO Technologies.
