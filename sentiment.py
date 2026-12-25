import argparse
import os
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

import json
from pathlib import Path


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def simple_tokenize(text: str):
    if text is None:
        return []
    text = str(text).lower()
    # 只保留字母数字和空格，避免奇怪符号
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return tokens


class Vocab:
    def __init__(self, max_size=20000, min_freq=2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.pad = "<pad>"
        self.unk = "<unk>"
        self.stoi = {self.pad: 0, self.unk: 1}
        self.itos = [self.pad, self.unk]

    def build(self, texts):
        counter = Counter()
        for t in texts:
            counter.update(simple_tokenize(t))

        words = [w for w, c in counter.items() if c >= self.min_freq]
        words.sort(key=lambda w: counter[w], reverse=True)
        words = words[: self.max_size - len(self.itos)]

        for w in words:
            self.stoi[w] = len(self.itos)
            self.itos.append(w)

    def encode(self, text):
        tokens = simple_tokenize(text)
        # 关键兜底：空句子也要返回至少一个 token
        if len(tokens) == 0:
            return [self.stoi[self.unk]]
        return [self.stoi.get(tok, self.stoi[self.unk]) for tok in tokens]


class TextClsDataset(Dataset):
    def __init__(self, texts, labels, vocab: Vocab, max_len=200):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = self.vocab.encode(self.texts[idx])[: self.max_len]
        length = len(ids)

        # 二次兜底
        if length <= 0:
            ids = [self.vocab.stoi[self.vocab.unk]]
            length = 1

        label = int(self.labels[idx])
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def collate_fn(batch):
    # 最终兜底：保证每个样本 length >= 1
    fixed_batch = []
    for ids, length, label in batch:
        if int(length.item()) <= 0:
            ids = torch.tensor([1], dtype=torch.long)  # <unk>
            length = torch.tensor(1, dtype=torch.long)
        fixed_batch.append((ids, length, label))

    lengths = torch.stack([b[1] for b in fixed_batch], dim=0)
    labels = torch.stack([b[2] for b in fixed_batch], dim=0)

    max_len = int(lengths.max().item())
    padded = torch.zeros((len(fixed_batch), max_len), dtype=torch.long)

    for i, (ids, length, _) in enumerate(fixed_batch):
        L = int(length.item())
        padded[i, :L] = ids[:L]

    return padded, lengths, labels


class RNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_dim=128,
        num_classes=2,
        rnn_type="rnn",
        num_layers=1,
        bidirectional=False,
        dropout=0.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[rnn_type]
        self.rnn_type = rnn_type

        self.rnn = rnn_cls(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x, lengths):
        emb = self.embedding(x)  # (B, T, E)

        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, h = self.rnn(packed)

        if self.rnn_type == "lstm":
            h = h[0]  # LSTM: (h_n, c_n)

        last = h[-1]  # (B, hidden)
        logits = self.fc(last)
        return logits


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss()

    for x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)
        logits = model(x, lengths)
        loss = loss_fn(logits, y)

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


def plot_curves(train_losses, val_losses, train_accs, val_accs, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure()
    plt.plot(train_losses, label="train_loss")
    plt.plot(val_losses, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(train_accs, label="train_acc")
    plt.plot(val_accs, label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "acc_curve.png"), dpi=200)
    plt.close()


def load_sst2():
    if all(Path(f"data/glue-{s}.arrow").exists() for s in ("train", "validation")):
        import pyarrow as pa
        ds = {s: pa.ipc.open_stream(f"data/glue-{s}.arrow").read_all().to_pydict()
              for s in ("train", "validation")}
    else:
        from datasets import load_dataset
        ds = load_dataset("nyu-mll/glue", "sst2")
    train_texts = ds["train"]["sentence"]
    train_labels = ds["train"]["label"]
    val_texts = ds["validation"]["sentence"]
    val_labels = ds["validation"]["label"]
    return train_texts, train_labels, val_texts, val_labels


def save_metadata(vocab, config, directory):
    for name, value in [("vocab", vocab.itos), ("config", config)]:
        Path(directory, name + ".json").write_text(json.dumps(value, indent=2), encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="rnn", choices=["rnn", "lstm", "gru"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--vocab_size", type=int, default=20000)
    ap.add_argument("--min_freq", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default="exp2_outputs")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    print("device:", device)
    print("cfg:", vars(args))

    # 数据
    train_texts, train_labels, val_texts, val_labels = load_sst2()
    print("data:", len(train_texts), len(val_texts))

    # 词表
    vocab = Vocab(max_size=args.vocab_size, min_freq=args.min_freq)
    vocab.build(train_texts)
    print("vocab_size(actual):", len(vocab.itos))

    # DataLoader
    train_ds = TextClsDataset(train_texts, train_labels, vocab, max_len=args.max_len)
    val_ds = TextClsDataset(val_texts, val_labels, vocab, max_len=args.max_len)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
    )

    # 模型
    model = RNNClassifier(
        vocab_size=len(vocab.itos),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        rnn_type=args.model,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    # 训练
    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss, total, correct = 0.0, 0, 0

        for x, lengths, y in tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs}"):
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)

            logits = model(x, lengths)
            loss = loss_fn(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            bs = x.size(0)
            total_loss += loss.item() * bs
            total += bs
            correct += (logits.argmax(dim=1) == y).sum().item()

        tr_loss = total_loss / total
        tr_acc = correct / total
        va_loss, va_acc = evaluate(model, val_loader, device)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        print(
            f"epoch {ep}: "
            f"train_loss={tr_loss:.4f}, train_acc={tr_acc:.4f}, "
            f"val_loss={va_loss:.4f}, val_acc={va_acc:.4f}"
        )

    # 保存结果
    plot_curves(train_losses, val_losses, train_accs, val_accs, args.out_dir)

    model_path = os.path.join(args.out_dir, f"model_{args.model}.pt")
    torch.save(model.state_dict(), model_path)
    save_metadata(vocab, vars(args), args.out_dir)
    print("saved:", model_path)

    # 保存预测样例
    model.eval()
    sample_path = os.path.join(args.out_dir, "pred_samples.txt")
    with open(sample_path, "w", encoding="utf-8") as f:
        for i in range(min(10, len(val_texts))):
            text = val_texts[i]
            ids = vocab.encode(text)[: args.max_len]
            if len(ids) == 0:
                ids = [vocab.stoi[vocab.unk]]
            x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
            lengths = torch.tensor([x.size(1)], dtype=torch.long)

            logits = model(x.to(device), lengths.to(device))
            pred = int(logits.argmax(dim=1).item())
            gold = int(val_labels[i])
            f.write(f"[gold={gold}] [pred={pred}] {text}\n")

    print("saved:", os.path.join(args.out_dir, "loss_curve.png"))
    print("saved:", os.path.join(args.out_dir, "acc_curve.png"))
    print("saved:", sample_path)
    print("done.")


if __name__ == "__main__":
    main()
