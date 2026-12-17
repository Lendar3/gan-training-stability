from torch import nn

LATENT_DIM = 64


def generator(variant="resize_conv"):
    layers = [
        nn.ConvTranspose2d(LATENT_DIM, 128, 4, 1, 0, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(),
    ]
    channels = (128, 64, 32, 16, 3)
    for inputs, outputs in zip(channels, channels[1:]):
        if variant == "transposed_conv":
            layers.append(nn.ConvTranspose2d(inputs, outputs, 4, 2, 1, bias=outputs == 3))
        else:
            layers.extend([
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(inputs, outputs, 3, 1, 1, bias=outputs == 3),
            ])
        if outputs != 3:
            layers.extend([nn.BatchNorm2d(outputs), nn.ReLU()])
    return nn.Sequential(*layers, nn.Tanh())


def discriminator():
    return nn.Sequential(
        nn.Conv2d(3, 16, 4, 2, 1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(16, 32, 4, 2, 1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(32, 64, 4, 2, 1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(64, 128, 4, 2, 1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(128, 1, 4),
        nn.Flatten(),
    )
