import argparse
import numpy as np
import matplotlib.pyplot as plt

import torch
from torchvision import datasets, transforms


def load_mnist(n_samples=2000, seed=42):
    tf = transforms.ToTensor()
    ds = datasets.MNIST(root="./data", train=True, download=True, transform=tf)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=n_samples, replace=False)

    X = []
    y = []
    for i in idx:
        img, label = ds[i]
        X.append(img.view(-1).numpy())  # 28*28 -> 784
        y.append(label)
    X = np.stack(X, axis=0).astype(np.float32)
    y = np.array(y, dtype=np.int64)
    return X, y


def pca_fit(X):
    """
    PCA 自实现：
    输入 X: (N, D)
    输出：
      mu: (D,)
      eigvecs: (D, D) 按特征值从大到小排序
      eigvals: (D,)
    """
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu

    # 协方差矩阵 (D, D)
    C = (Xc.T @ Xc) / (Xc.shape[0] - 1)

    # 对称矩阵用 eigh 更稳定
    eigvals, eigvecs = np.linalg.eigh(C)

    # 从大到小排序
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    return mu.squeeze(0), eigvecs, eigvals


def pca_transform(X, mu, eigvecs, k):
    Xc = X - mu
    W = eigvecs[:, :k]          # (D, k)
    Z = Xc @ W                  # (N, k)
    return Z


def pca_inverse(Z, mu, eigvecs, k):
    W = eigvecs[:, :k]          # (D, k)
    Xhat = Z @ W.T + mu         # (N, D)
    return Xhat


def plot_2d(Z, y, out_png="pca_2d.png"):
    plt.figure(figsize=(8, 6))
    for digit in range(10):
        m = (y == digit)
        plt.scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.6, label=str(digit))
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("MNIST PCA 2D Projection (Self-Implemented)")
    plt.legend(ncol=5, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)


def plot_reconstruction(X, Xhat, out_png="pca_recon.png", n_show=10):
    plt.figure(figsize=(2*n_show, 4))
    for i in range(n_show):
        plt.subplot(2, n_show, i + 1)
        plt.imshow(X[i].reshape(28, 28), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title("Original")

        plt.subplot(2, n_show, n_show + i + 1)
        plt.imshow(Xhat[i].reshape(28, 28), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title("Reconstructed")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="样本数量")
    ap.add_argument("--k2d", type=int, default=2, help="用于2D可视化的主成分数")
    ap.add_argument("--krecon", type=int, default=64, help="用于重构的主成分数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X, y = load_mnist(n_samples=args.n, seed=args.seed)
    mu, eigvecs, eigvals = pca_fit(X)

    # 2D 可视化
    Z2 = pca_transform(X, mu, eigvecs, k=args.k2d)
    plot_2d(Z2, y, out_png=f"pca_2d_k{args.k2d}.png")

    # 重构可视化
    Zk = pca_transform(X, mu, eigvecs, k=args.krecon)
    Xhat = pca_inverse(Zk, mu, eigvecs, k=args.krecon)
    plot_reconstruction(X, Xhat, out_png=f"pca_recon_k{args.krecon}.png", n_show=10)

    # 简单指标：重构误差
    mse = np.mean((X - Xhat) ** 2)
    print(f"reconstruction MSE (k={args.krecon}): {mse:.6f}")


if __name__ == "__main__":
    main()
