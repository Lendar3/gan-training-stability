import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from src.models import LATENT_DIM

BATCH = 64


def pixels01(images):
    if images.dtype == torch.uint8:
        return images.float() / 255
    return (images + 1) / 2


def distance(first, second):
    mean_a, covariance_a = first
    mean_b, covariance_b = second
    values, vectors = np.linalg.eigh(covariance_a)
    root_a = (vectors * np.sqrt(values.clip(0))) @ vectors.T
    cross = root_a @ covariance_b @ root_a
    eigenvalues = np.linalg.eigvalsh((cross + cross.T) / 2).clip(0)
    return float(max(0, np.square(mean_a - mean_b).sum()
                     + np.trace(covariance_a + covariance_b) - 2 * np.sqrt(eigenvalues).sum()))


class Evaluator:
    def __init__(self, train, class_count, device):
        self.device = device
        self.extractor = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
        self.extractor = self.extractor.features.eval().requires_grad_(False).to(device)
        per_class = len(train) // class_count
        reference = train.reshape(class_count, per_class, 3, 64, 64)[:, :12].flatten(0, 1)
        features = self.features(reference)
        self.centroids = F.normalize(features, dim=1).reshape(class_count, -1, features.size(1)).mean(1)
        self.centroids = F.normalize(self.centroids, dim=1)
        self.mean = features.mean(0)
        # Fit the 64-dimensional projection on real training images only.
        matrix = (features - self.mean).numpy().astype(np.float64)
        _, vectors = np.linalg.eigh(matrix.T @ matrix)
        self.projection = torch.from_numpy(vectors[:, -64:].copy()).float()

    @torch.inference_mode()
    def features(self, images):
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        features = []
        for batch in images.split(BATCH):
            batch = pixels01(batch.to(self.device))
            batch = F.interpolate(batch, (112, 112), mode="bilinear", align_corners=False)
            features.append(self.extractor((batch - mean) / std).mean((2, 3)).cpu())
        return torch.cat(features)

    def describe(self, images):
        features = self.features(images)
        projected = ((features - self.mean) @ self.projection).numpy().astype(np.float64)
        predictions = (F.normalize(features, dim=1) @ self.centroids.T).argmax(1)
        counts = torch.bincount(predictions, minlength=len(self.centroids)).numpy()
        probabilities = counts[counts > 0] / len(images)
        return {
            "moments": (projected.mean(0), np.cov(projected, rowvar=False)),
            "predictions": predictions,
            "class_counts": counts.tolist(),
            "effective_classes": float(np.exp(-(probabilities * np.log(probabilities)).sum())),
            "top_class_share": float(probabilities.max()),
            "pixel_std": float(pixels01(images).std(dim=0, correction=0).mean()),
            "feature_spread": float(np.sqrt(np.var(projected, axis=0).sum())),
        }

    def measure(self, images, real_moments):
        measured = self.describe(images)
        measured["feature_distance"] = distance(measured.pop("moments"), real_moments)
        measured.pop("predictions")
        return measured


def noise(count, random):
    return torch.randn(count, LATENT_DIM, 1, 1, generator=random)


@torch.inference_mode()
def generate(model, latent, device):
    model.eval()
    return torch.cat([model(batch.to(device)).cpu() for batch in latent.split(BATCH)])
