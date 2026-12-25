"""Rebuild legacy metadata, evaluate SST-2, or predict one sentence."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sentiment import (Vocab, RNNClassifier, TextClsDataset, collate_fn,
                       load_sst2, save_metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?")
    parser.add_argument("--directory", type=Path, default=Path("exp2_outputs"))
    parser.add_argument("--legacy", action="store_true", help="Rebuild original default RNN vocabulary")
    args = parser.parse_args()
    root = args.directory
    if args.legacy:
        train, _, _, _ = load_sst2()
        vocab = Vocab()
        vocab.build(train)
        save_metadata(vocab, dict(model="rnn", embed_dim=128, hidden_dim=128, max_len=200), root)
    config = json.loads((root / "config.json").read_text(encoding="utf8"))
    vocab = Vocab()
    vocab.itos = json.loads((root / "vocab.json").read_text(encoding="utf8"))
    vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    kind = config["model"]
    model = RNNClassifier(vocab_size=len(vocab.itos), embed_dim=config["embed_dim"],
                          hidden_dim=config["hidden_dim"], rnn_type=kind)
    model.load_state_dict(torch.load(root / f"model_{kind}.pt", map_location="cpu", weights_only=True))
    model.eval()
    if args.text is None:
        _, _, texts, labels = load_sst2()
    else:
        texts, labels = [args.text], [0]
    data = TextClsDataset(texts, labels, vocab, max_len=config["max_len"])
    hits = 0
    with torch.inference_mode():
        for x, lengths, y in DataLoader(data, batch_size=64, collate_fn=collate_fn):
            logits = model(x, lengths)
            hits += (logits.argmax(1) == y).sum().item()
            if args.text is not None:
                print("positive probability:", logits.softmax(1)[0, 1].item())
    if args.text is None:
        print(f"SST-2 validation: {hits}/{len(data)} = {hits / len(data):.4f}")


if __name__ == "__main__":
    main()
