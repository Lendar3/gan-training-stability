from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torchvision.datasets.utils import download_url

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WEIGHTS = DATA / "weights"
URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
PREFIX = "tiny-imagenet-200/"
SPLIT_SEED = 42


def load_data(train_per_class, test_offset=10):
    archive = DATA / "raw" / "tiny-imagenet-200.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=archive.parent) as folder:
            download_url(URL, folder, archive.name)
            downloaded = Path(folder) / archive.name
            with ZipFile(downloaded) as dataset:
                dataset.getinfo(PREFIX + "wnids.txt")
            downloaded.replace(archive)

    with ZipFile(archive) as dataset:
        names = dataset.namelist()
        classes = sorted(dataset.read(PREFIX + "wnids.txt").decode().split())
        rng = np.random.default_rng(SPLIT_SEED)
        train_paths = {label: [] for label in classes}
        for path in names:
            parts = path.split("/")
            if len(parts) == 5 and parts[1] == "train" and path.endswith(".JPEG"):
                train_paths[parts[2]].append(path)

        train = []
        validation = []
        test = []
        annotations = dataset.read(PREFIX + "val/val_annotations.txt").decode()
        val_paths = {label: [] for label in classes}
        for line in annotations.splitlines():
            filename, label, *_ = line.split()
            val_paths[label].append(PREFIX + "val/images/" + filename)

        for label in classes:
            train.extend(rng.permutation(sorted(train_paths[label]))[:train_per_class])
            held_out = rng.permutation(sorted(val_paths[label]))
            validation.extend(held_out[:5])
            test.extend(held_out[test_offset:test_offset + 5])

        def images(paths):
            pixels = np.empty((len(paths), 64, 64, 3), dtype=np.uint8)
            for index, path in enumerate(paths):
                with dataset.open(str(path)) as stream, Image.open(stream) as image:
                    pixels[index] = image.convert("RGB")
            return torch.from_numpy(pixels).permute(0, 3, 1, 2)

        return images(train), images(validation), images(test), classes
