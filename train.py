"""Train MasterModel on data/text.txt.

Runs on CPU in a few minutes (the model is tiny). Works unchanged on Google
Colab: it picks CUDA automatically when a GPU is present.

    python train.py                       # defaults
    python train.py --epochs 300 --embedding-dim 32

The checkpoint stores both the weights and the model config, so app.py can
rebuild the right architecture when loading it.
"""
import argparse
import random

import torch
from torch import nn

from v1.MasterModel import MasterModel
from v1.MasterTokenizer import MasterTokenizer
from v1.TextDataset import TextDataset, pad_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/text.txt")
    ap.add_argument("--tokenizer", default="v1/tokenizer.json")
    ap.add_argument("--out", default="v1/master_model_trained.pth")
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
    torch.save({"config": config, "state_dict": model.state_dict()}, args.out)
    print(f"saved -> {args.out}")

    for prompt in ["the capital of france is", "paris is known for", "rome is in"]:
        with torch.no_grad():
            out = model.generate(tokenizer.encode(prompt), max_new_tokens=12)
        print(f"  {prompt!r} -> {tokenizer.decode(out)!r}")


if __name__ == "__main__":
    main()
