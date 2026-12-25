import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        # 784 -> 256 -> latent
        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(True),
            nn.Linear(256, latent_dim),
        )
        # latent -> 256 -> 784
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 784),
            nn.Sigmoid(),  # 输出在 [0,1]
        )

    def forward(self, x):
        z = self.encoder(x)
        xhat = self.decoder(z)
        return xhat, z


def plot_loss(loss_list, out_png="ae_loss.png"):
    plt.figure()
    plt.plot(loss_list)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("AutoEncoder Training Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)


@torch.no_grad()
def save_reconstructions(model, loader, device, out_png="ae_recon.png", n_show=10):
    model.eval()
    x, _ = next(iter(loader))
    x = x.to(device).view(x.size(0), -1)
    xhat, _ = model(x)

    x = x.cpu().numpy()
    xhat = xhat.cpu().numpy()

    plt.figure(figsize=(2*n_show, 4))
    for i in range(n_show):
        plt.subplot(2, n_show, i + 1)
        plt.imshow(x[i].reshape(28, 28), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title("Original")

        plt.subplot(2, n_show, n_show + i + 1)
        plt.imshow(xhat[i].reshape(28, 28), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title("Reconstructed")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)


@torch.no_grad()
def latent_2d_plot(model, loader, device, out_png="ae_latent2d.png", max_points=3000):
    model.eval()
    Z = []
    Y = []
    for x, y in loader:
        x = x.to(device).view(x.size(0), -1)
        _, z = model(x)
        Z.append(z.cpu())
        Y.append(y)
        if sum(t.size(0) for t in Z) >= max_points:
            break
    Z = torch.cat(Z, dim=0).numpy()
    Y = torch.cat(Y, dim=0).numpy()

    plt.figure(figsize=(8, 6))
    for digit in range(10):
        m = (Y == digit)
        plt.scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.6, label=str(digit))
    plt.xlabel("z1")
    plt.ylabel("z2")
    plt.title("AutoEncoder Latent Space (2D)")
    plt.legend(ncol=5, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)


def main():
    torch.manual_seed(42)
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--out_dir", type=str, default="exp4_outputs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    tf = transforms.ToTensor()
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = AutoEncoder(latent_dim=args.latent_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    losses = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        cnt = 0

        for x, _ in tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs}"):
            x = x.to(device).view(x.size(0), -1)
            xhat, _ = model(x)
            loss = loss_fn(xhat, x)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            bs = x.size(0)
            total += loss.item() * bs
            cnt += bs

        ep_loss = total / cnt
        losses.append(ep_loss)
        print(f"epoch {ep}: train_mse={ep_loss:.6f}")

    dt = time.time() - t0
    print("time_sec:", round(dt, 1))

    # 保存
    model_path = os.path.join(args.out_dir, f"ae_latent{args.latent_dim}.pt")
    torch.save(model.state_dict(), model_path)
    print("saved:", model_path)

    # 出图：loss 曲线 + 重构图
    plot_loss(losses, out_png=os.path.join(args.out_dir, f"loss_{args.latent_dim}.png"))
    save_reconstructions(model, test_loader, device, out_png=os.path.join(args.out_dir, f"recon_{args.latent_dim}.png"), n_show=10)

    # latent_dim=2 时，额外画 latent 2D 分布图
    if args.latent_dim == 2:
        latent_2d_plot(model, test_loader, device, out_png=os.path.join(args.out_dir, "ae_latent2d.png"))


if __name__ == "__main__":
    main()
