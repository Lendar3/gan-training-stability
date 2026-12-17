import csv
import json
from time import perf_counter

import torch
from torch import nn
from torchvision.utils import save_image

from src.data import WEIGHTS
from src.evaluate import generate, noise, pixels01
from src.models import discriminator, generator

LR_D = 0.0002
BASELINE_LR_G = 0.0002
HIGH_LR_G = 0.002
DEFAULT_EPOCHS = 24
BATCH_SIZE = 64
FIELDS = ("g_loss", "d_loss", "d_real", "d_fake", "d_fake_for_g")


def save_grid(images, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(pixels01(images[:36]), path, nrow=6, padding=2, pad_value=0.15)


def train(images, evaluator, reference, output, group, name, epochs, lr_g, seed, device):
    start = perf_counter()
    torch.manual_seed(seed)
    g = generator().to(device)
    d = discriminator().to(device)
    for model in (g, d):
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(layer.weight, 0, 0.02)

    opt_g = torch.optim.Adam(g.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=LR_D, betas=(0.5, 0.999))
    loss = nn.BCEWithLogitsLoss()
    shuffle = torch.Generator().manual_seed(seed + 1000)
    train_noise = torch.Generator().manual_seed(seed + 2000)
    sample_noise = torch.Generator().manual_seed(seed + 3000)
    fixed = noise(36, sample_noise)
    run_dir = output / name
    figures = output / "figures" / "validation" / name
    run_dir.mkdir(parents=True)
    history = []
    measurements = []

    for epoch in range(epochs + 1):
        if epoch:
            g.train()
            totals = torch.zeros(len(FIELDS), device=device)
            batches = torch.randperm(len(images), generator=shuffle).split(BATCH_SIZE)
            for batch in batches:
                real = pixels01(images[batch].to(device)) * 2 - 1
                fake = g(noise(len(real), train_noise).to(device))

                opt_d.zero_grad(set_to_none=True)
                real_logits = d(real)
                fake_logits = d(fake.detach())
                d_loss = (loss(real_logits, torch.ones_like(real_logits))
                          + loss(fake_logits, torch.zeros_like(fake_logits))) / 2
                d_loss.backward()
                opt_d.step()

                d.requires_grad_(False)
                opt_g.zero_grad(set_to_none=True)
                generator_logits = d(fake)
                g_loss = loss(generator_logits, torch.ones_like(generator_logits))
                g_loss.backward()
                opt_g.step()
                d.requires_grad_(True)

                with torch.no_grad():
                    totals += len(real) * torch.stack((
                        g_loss, d_loss, real_logits.sigmoid().mean(),
                        fake_logits.sigmoid().mean(), generator_logits.sigmoid().mean(),
                    ))

            row = dict(zip(FIELDS, (totals / len(images)).tolist()))
            history.append({"epoch": epoch, **row})
            print(f"{name} epoch {epoch:02}/{epochs}: "
                  f"G={row['g_loss']:.3f} D={row['d_loss']:.3f} "
                  f"D(real)={row['d_real']:.3f} D(fake)={row['d_fake']:.3f}", flush=True)

        if epoch in {0, 1, epochs} or epoch % 6 == 0:
            samples = generate(g, noise(1000, sample_noise), device)
            save_grid(generate(g, fixed, device), figures / f"fixed_{name}_{epoch:02}.png")
            save_grid(samples, figures / f"fresh_{name}_{epoch:02}.png")
            measures = evaluator.measure(samples, reference)
            measurements.append({"epoch": epoch, **measures})
            print(f"  distance={measures['feature_distance']:.1f}, "
                  f"effective classes={measures['effective_classes']:.1f}", flush=True)

        with (run_dir / "history.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=("epoch", *FIELDS))
            writer.writeheader()
            writer.writerows(history)
        (run_dir / "validation.json").write_text(json.dumps(measurements, indent=2))

    checkpoint = WEIGHTS / group / f"{name}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "generator": g.state_dict(), "discriminator": d.state_dict(),
        "epochs": epochs, "lr_g": lr_g, "lr_d": LR_D, "seed": seed,
        "model": "resize_conv", "test_offset": 10,
        "train_per_class": len(images) // 200, "seconds": perf_counter() - start,
    }, checkpoint)
    return checkpoint
