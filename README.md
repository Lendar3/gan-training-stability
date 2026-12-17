# GAN Training Stability on Tiny ImageNet

A compact PyTorch GAN that generates 64 × 64 RGB images from noise. The main experiment compares two generator learning rates across three paired seeds and checks for mode collapse using saved images and independent feature metrics.

![Generated images from two 24-epoch runs and one exploratory 100-epoch run](docs/figures/generated-samples.jpg)

*Each panel shows 36 images from fresh noise at the end of one run. Color and texture vary across samples, while recognizable objects are rare.*

## Model and experiment

The generator maps a 64-dimensional Gaussian vector to a 4 × 4 feature map, then uses four upsampling and convolution blocks to produce an RGB image. The discriminator reduces a 64 × 64 image to a single real/fake logit. Each batch updates the discriminator first, then backpropagates through the updated discriminator with its weights frozen to update the generator. Both networks use Adam and binary cross-entropy with logits.

| Setting | Main experiment |
|---|---|
| Dataset | Tiny ImageNet, 200 classes |
| Split | 4,800 train, 1,000 validation, 1,000 test |
| Sampling | 24 training images and 5 images per held-out split per class |
| Generator learning rate | 0.0002 or 0.002 |
| Discriminator learning rate | 0.0002 |
| Budget | 24 epochs, batch size 64 |
| Paired seeds | 42, 43, 44 |
| Recorded device | Apple MPS |

The training subset comes from the official train archive. The held-out splits are disjoint subsets of the labeled validation archive. Both variants in each pair start with the same weights and use the same batch order and noise streams.

## Results

![Six training curves for both learning rates across three paired seeds](docs/figures/training-curves.png)

*Blue is the baseline. Orange is the higher generator learning rate. Line style identifies the seed. The two bottom-right panels use validation images to track changes over training.*

| Final held-out evaluation | Seeds | Feature distance ↓ | Effective classes ↑ |
|---|---|---:|---:|
| Generator LR 0.0002 | 42, 43, 44 | 197.77 | 8.27 |
| Generator LR 0.002 | 42, 43, 44 | 190.78 | 9.44 |
| Real-image reference | — | 4.98 | 179.75 |

The higher learning rate improved both metrics in two of three pairs. Seed 44 accounted for most of the average improvement in feature distance. Coverage remained narrow for both configurations, and generated grids contained repeated textures. The result describes this setup and small sample of seeds.

### How the metrics work

- **Feature distance** is the Fréchet distance between the first two moments of real and generated features from frozen MobileNetV2. Before computing moments, features are projected to 64 components with PCA fitted on training images. The value is specific to this extractor and protocol.
- **Effective classes** is the exponential of the entropy of nearest-centroid assignments. The centroids come from real training images. Assignments measure coverage in feature space and can include pictures without identifiable objects.
- **Real-image reference** uses the two real held-out sets for feature distance and the real test set for class coverage. Each model is compared on 1,000 real and 1,000 independently generated images.

The [24-epoch summary](docs/metrics/comparison-24-epochs.json) contains individual runs and complete class counts. Two additional single-seed runs explored different budgets and generator learning rates. Their final feature distances were 131.82 at 100 epochs and 156.72 at 1,000 epochs. In the 1,000-epoch run, validation distance reached 92.16 at epoch 204 before rising to 158.10 at epoch 1,000. These runs differ in both budget and learning rate. [100-epoch results](docs/metrics/exploratory-100-epochs.json) · [1,000-epoch results](docs/metrics/exploratory-1000-epochs.json) · [Extended training curves](docs/figures/extended-training.png)

## Run locally

Tested with Python 3.13.9 and Apple MPS. The program also supports CPU and CUDA. Install a PyTorch and torchvision build that matches your platform if you use CUDA. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
git clone https://github.com/Lendar3/gan-training-stability.git
cd gan-training-stability
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The menu runs the comparison, trains a custom configuration, or evaluates saved weights. The first run downloads the Tiny ImageNet archive and the pretrained MobileNetV2 weights. [Tiny ImageNet archive](https://cs231n.stanford.edu/tiny-imagenet-200.zip)

To reproduce the main comparison from the command line:

```bash
python main.py --compare --epochs 24 --seeds 42 43 44 --name tiny-imagenet
```

Training writes checkpoints under `data/weights/` and outputs under `results/`. Each run saves fixed-noise grids for tracking the same inputs, fresh-noise grids for inspecting diversity, loss histories, and a final evaluation summary.

| File | Role |
|---|---|
| `main.py` | CLI, experiment orchestration, held-out evaluation |
| `src/data.py` | Archive download and fixed stratified splits |
| `src/models.py` | Generator and discriminator |
| `src/train.py` | Alternating training updates and checkpoints |
| `src/evaluate.py` | MobileNetV2 features, PCA, and diversity metrics |
| `src/plots.py` | Training curves and image grids |

Course project for PJATK UGP. The dataset archive and model weights are downloaded locally.
