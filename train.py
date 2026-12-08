"""Train MasterModel on data/text.txt.

Runs on CPU in a few minutes (the model is tiny). Works unchanged on Google
Colab: it picks CUDA automatically when a GPU is present.

    python train.py                       # trains v1 (defaults)
    python train.py --version v2          # trains the v2 model code
    python train.py --epochs 300 --embedding-dim 32

The checkpoint stores both the weights and the model config, so app.py can
rebuild the right architecture when loading it.
"""
import argparse
import importlib
import random

import torch
from torch import nn

VERSIONS = ("v1", "v2")


def load_version(version):
    """Import MasterModel / MasterTokenizer / TextDataset from v1/ or v2/."""
    model_mod = importlib.import_module(f"{version}.MasterModel")
    tok_mod = importlib.import_module(f"{version}.MasterTokenizer")
    data_mod = importlib.import_module(f"{version}.TextDataset")
    return model_mod.MasterModel, tok_mod.MasterTokenizer, data_mod.TextDataset, data_mod.pad_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=VERSIONS, default="v1",
                    help="which model code folder to train")
    ap.add_argument("--data", default="data/text.txt")
    ap.add_argument("--tokenizer", default=None,
                    help="default: <version>/tokenizer.json")
    ap.add_argument("--out", default=None,
                    help="default: <version>/master_model_trained.pth")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--context-length", type=int, default=32)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--num-heads", type=int, default=2)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.tokenizer = args.tokenizer or f"{args.version}/tokenizer.json"
    args.out = args.out or f"{args.version}/master_model_trained.pth"
    MasterModel, MasterTokenizer, TextDataset, pad_id = load_version(args.version)
    print(f"training {args.version} -> {args.out}")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = MasterTokenizer(args.tokenizer)
    with open(args.data, encoding="utf-8") as f:
        text = " ".join(f.read().split())  # normalise whitespace / newlines
    token_ids = tokenizer.encode(text).tolist()
    unk = tokenizer.vocab["<unk>"]
    print(f"{len(token_ids)} tokens, {token_ids.count(unk)} unknown")

    dataset = TextDataset(token_ids, args.context_length, args.stride)
    print(f"{len(dataset)} training windows, device={args.device}")

    config = dict(
        vocab_size=len(tokenizer.vocab),
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        context_length=args.context_length,
    )
    model = MasterModel(**config, device=args.device).to(args.device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    # The model works on one unbatched sequence at a time (2-D attention),
    # so we iterate over windows one by one.
    order = list(range(len(dataset)))
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(order)
        total = 0.0
        for i in order:
            x, y = dataset[i]
            logits = model(x.to(args.device))
            loss = loss_fn(logits, y.to(args.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        scheduler.step()
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:4d}  loss {total / len(dataset):.4f}")

    model.eval()
    model.device = "cpu"
    model.to("cpu")
    torch.save({"version": args.version, "config": config,
                "state_dict": model.state_dict()}, args.out)
    print(f"saved -> {args.out}")

    for prompt in ["the capital of france is", "paris is known for", "rome is in"]:
        with torch.no_grad():
            out = model.generate(tokenizer.encode(prompt), max_new_tokens=12)
        print(f"  {prompt!r} -> {tokenizer.decode(out)!r}")


if __name__ == "__main__":
    main()
