import argparse
from datetime import datetime
import json

import torch

from src.data import RESULTS, WEIGHTS, load_data
from src.evaluate import Evaluator, distance, generate, noise
from src.models import generator
from src.train import BASELINE_LR_G, DEFAULT_EPOCHS, HIGH_LR_G, LR_D, save_grid, train

TRAIN_PER_CLASS = 24
SEEDS = (42, 43, 44)


def available_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def test_model(checkpoint, evaluator, test, reference, output, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = generator(saved.get("model", "transposed_conv")).to(device)
    model.load_state_dict(saved["generator"])
    random = torch.Generator().manual_seed(saved["seed"] + 4000)
    samples = generate(model, noise(len(test), random), device)
    values = evaluator.measure(samples, reference["moments"])
    save_grid(samples, output / "figures" / "test" / f"{checkpoint.stem}.png")
    metadata = {key: value for key, value in saved.items()
                if key not in {"generator", "discriminator"}}
    return {"run": checkpoint.stem, **metadata, **values}


def real_summary(reference, labels):
    return {
        **{key: value for key, value in reference.items() if key not in {"moments", "predictions"}},
        "centroid_accuracy": float((reference["predictions"] == labels).float().mean()),
    }


def run_experiment(configurations, epochs, group, device):
    output = RESULTS / group
    output.mkdir(parents=True)
    images, validation, test, classes = load_data(TRAIN_PER_CLASS)
    evaluator = Evaluator(images, len(classes), device)
    validation_reference = evaluator.describe(validation)
    for split, dataset in [("validation", validation), ("test", test)]:
        random = torch.Generator().manual_seed(42)
        save_grid(dataset[torch.randperm(len(dataset), generator=random)],
                  output / "figures" / split / "real.png")

    checkpoints = []
    for name, lr_g, seed in configurations:
        checkpoints.append(train(images, evaluator, validation_reference["moments"],
                                 output, group, name, epochs, lr_g, seed, device))

    reference = evaluator.describe(test)
    labels = torch.arange(len(classes)).repeat_interleave(len(test) // len(classes))
    results = [test_model(path, evaluator, test, reference, output, device) for path in checkpoints]
    summary = {
        "device": device, "classes": classes,
        "real_validation": real_summary(validation_reference, labels),
        "real_test": real_summary(reference, labels),
        "real_to_real_distance": distance(validation_reference["moments"], reference["moments"]),
        "runs": results,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    from src.plots import plot_experiment, plot_samples
    plot_experiment(output, results)
    plot_samples(output, results)
    print(f"Results: {output}")


def evaluate_saved(device):
    checkpoints = sorted(WEIGHTS.glob("*/*.pt"))
    if not checkpoints:
        print("No saved checkpoints.")
        return
    for index, path in enumerate(checkpoints, start=1):
        print(f"{index}. {path.parent.name}/{path.stem}")
    choice = int(input("Choose a checkpoint (0 to go back): "))
    if 1 <= choice <= len(checkpoints):
        checkpoint = checkpoints[choice - 1]
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        images, _, test, classes = load_data(saved["train_per_class"], saved.get("test_offset", 5))
        evaluator = Evaluator(images, len(classes), device)
        output = RESULTS / checkpoint.parent.name
        values = test_model(checkpoint, evaluator, test, evaluator.describe(test), output, device)
        printable = {key: value for key, value in values.items() if key != "class_counts"}
        print(json.dumps(printable, indent=2))


def compare(epochs, seeds, name, device):
    group = f"compare_{epochs}ep_lrG-{BASELINE_LR_G:g}-vs-{HIGH_LR_G:g}_lrD-{LR_D:g}_{name}"
    configurations = []
    for seed in seeds:
        configurations.extend([
            (run_name("baseline", BASELINE_LR_G, epochs, seed), BASELINE_LR_G, seed),
            (run_name("high_lr", HIGH_LR_G, epochs, seed), HIGH_LR_G, seed),
        ])
    run_experiment(configurations, epochs, group, device)


def run_name(variant, lr_g, epochs, seed):
    return f"{variant}_{epochs}ep_lrG-{lr_g:g}_lrD-{LR_D:g}_s{seed}"


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def main():
    parser = argparse.ArgumentParser(description="Tiny ImageNet GAN stability experiment")
    parser.add_argument("--compare", action="store_true", help="run both configurations without the menu")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--name", default=None, help="directory name for this comparison")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=available_device())
    args = parser.parse_args()
    torch.set_num_threads(4)

    if args.compare:
        compare(args.epochs, args.seeds, args.name or timestamp(), args.device)
        return

    while True:
        print("\n1. Compare both configurations\n2. Train a custom GAN"
              "\n3. Evaluate a saved GAN on the test split\n0. Exit")
        choice = input("Choose an option: ").strip()
        if choice == "0":
            return
        if choice == "1":
            compare(args.epochs, args.seeds, timestamp(), args.device)
        if choice == "2":
            epochs = int(input(f"Number of epochs [{DEFAULT_EPOCHS}]: ") or DEFAULT_EPOCHS)
            lr_g = float(input(f"Generator learning rate [{BASELINE_LR_G}]: ") or BASELINE_LR_G)
            name = run_name("custom", lr_g, epochs, 42)
            run_experiment([(name, lr_g, 42)], epochs, f"{name}_{timestamp()}", args.device)
        if choice == "3":
            evaluate_saved(args.device)


if __name__ == "__main__":
    main()
