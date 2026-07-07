"""Train TinyGPT on a character-level corpus.

Run:
    python -m tiny_gpt.train

Produces:
    out/tiny_gpt.pt        -- checkpoint (weights + vocab + config)
    out/loss_curve.png      -- train/val loss, useful evidence for Phase 4's
                               "here's what I actually built" story

This is a plain training loop -- no framework (no HF Trainer, no Lightning)
so every line is visible: get a batch, forward, backward, step.
"""

from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import torch

from tiny_gpt.model import GPTConfig, TinyGPT

ROOT = pathlib.Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "input.txt"
OUT_DIR = ROOT / "out"

# Training hyperparameters. Small on purpose -- this should train on a
# laptop CPU in a few minutes. Bump n_layer/n_embd/max_iters up once you
# want a stronger model; the code doesn't change.
BATCH_SIZE = 32
BLOCK_SIZE = 128
MAX_ITERS = 3000
EVAL_INTERVAL = 200
EVAL_ITERS = 50
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_data() -> tuple[torch.Tensor, torch.Tensor, dict, dict]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python -m data.get_dataset` first."
        )
    text = DATA_PATH.read_text()

    # Character-level tokenizer: the entire "vocabulary" is just the unique
    # characters in the corpus. No BPE, no subword merges -- deliberately
    # the simplest possible tokenizer so it doesn't obscure the model.
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    return train_data, val_data, stoi, itos


def get_batch(data: torch.Tensor, block_size: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Sample random starting offsets, then take the next `block_size` chars
    # as input and the same window shifted by one as the target -- this is
    # what makes it "next-token prediction" rather than needing labels.
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model: TinyGPT, train_data, val_data) -> dict[str, float]:
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for i in range(EVAL_ITERS):
            x, y = get_batch(data, BLOCK_SIZE, BATCH_SIZE)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    train_data, val_data, stoi, itos = load_data()

    config = GPTConfig(vocab_size=len(stoi), block_size=BLOCK_SIZE)
    model = TinyGPT(config).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyGPT: {n_params/1e6:.2f}M params, device={DEVICE}, vocab_size={config.vocab_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    history = {"iter": [], "train": [], "val": []}
    for it in range(MAX_ITERS + 1):
        if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
            losses = estimate_loss(model, train_data, val_data)
            history["iter"].append(it)
            history["train"].append(losses["train"])
            history["val"].append(losses["val"])
            print(f"step {it:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")

        x, y = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(
        {"model_state": model.state_dict(), "config": config, "stoi": stoi, "itos": itos},
        OUT_DIR / "tiny_gpt.pt",
    )
    print(f"Saved checkpoint to {OUT_DIR / 'tiny_gpt.pt'}")

    plt.figure(figsize=(6, 4))
    plt.plot(history["iter"], history["train"], label="train")
    plt.plot(history["iter"], history["val"], label="val")
    plt.xlabel("iteration")
    plt.ylabel("cross-entropy loss")
    plt.title("TinyGPT training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "loss_curve.png", dpi=150)
    print(f"Saved loss curve to {OUT_DIR / 'loss_curve.png'}")


if __name__ == "__main__":
    main()
