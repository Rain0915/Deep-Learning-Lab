"""Compare reconstruction on the same 10,000 held-out MNIST images."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.datasets import MNIST
from ae_mnist import AutoEncoder
from pca_mnist import pca_fit, pca_transform, pca_inverse


def main():
    train = MNIST("data", train=True, download=True).data
    test = MNIST("data", train=False, download=True).data
    x = test.flatten(1).float() / 255
    mu, basis, values = pca_fit(train.flatten(1).numpy().astype("float32") / 255)
    out = Path("results")
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(np.cumsum(values) / values.sum(), color="#087f87")
    ax.set(xlabel="Principal components", ylabel="Cumulative explained variance", xlim=(0, 200))
    ax.grid(alpha=.2)
    fig.savefig(out / "variance.png", dpi=150)
    samples = {"Input": x}
    rows = ["dimension,pca_mse,ae_mse"]
    for k in [2, 32]:
        model = AutoEncoder(k)
        model.load_state_dict(torch.load(f"exp4_outputs/ae_latent{k}.pt",
                                         map_location="cpu", weights_only=True))
        model.eval()
        with torch.inference_mode():
            ae, _ = model(x)
        pca = torch.from_numpy(pca_inverse(pca_transform(x.numpy(), mu, basis, k), mu, basis, k))
        rows.append(f"{k},{(pca - x).square().mean():.6f},{(ae - x).square().mean():.6f}")
        samples[f"PCA {k}"] = pca
        samples[f"AE {k}"] = ae
    fig, axes = plt.subplots(len(samples), 10, figsize=(11, 5), layout="constrained")
    for panels, (name, batch) in zip(axes, samples.items()):
        for panel, image in zip(panels, batch):
            panel.imshow(image.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            panel.set(xticks=[], yticks=[])
        panels[0].set_ylabel(name, rotation=0, labelpad=28)
    fig.savefig(out / "reconstruction.png", dpi=150)
    print(*rows, sep="\n")
    (out / "metrics.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
