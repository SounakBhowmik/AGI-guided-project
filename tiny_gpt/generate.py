"""Sample text from a trained TinyGPT checkpoint.

Run:
    python -m tiny_gpt.generate --prompt "ROMEO:" --tokens 300

At the model sizes and training budget in train.py, expect recognizable
Shakespeare-ish *shape* (character names, line breaks, archaic words) but
frequently broken grammar and invented words -- that gap between "shape"
and "meaning" is itself worth noticing: it's a small-scale version of the
same jaggedness Karpathy talks about in much larger models.
"""

from __future__ import annotations

import argparse
import pathlib

import torch

from tiny_gpt.model import TinyGPT

CKPT_PATH = pathlib.Path(__file__).parent.parent / "out" / "tiny_gpt.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="\n", help="seed text to continue from")
    parser.add_argument("--tokens", type=int, default=300, help="number of characters to generate")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"{CKPT_PATH} not found. Run `python -m tiny_gpt.train` first.")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    # weights_only=False: the checkpoint bundles a GPTConfig dataclass and
    # vocab dicts alongside the tensor weights, not just tensors.
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)

    model = TinyGPT(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    stoi, itos = ckpt["stoi"], ckpt["itos"]
    unknown = [c for c in args.prompt if c not in stoi]
    if unknown:
        raise ValueError(f"Prompt contains characters not in training vocab: {unknown!r}")

    idx = torch.tensor([[stoi[c] for c in args.prompt]], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=args.tokens, temperature=args.temperature, top_k=args.top_k)
    text = "".join(itos[i] for i in out[0].tolist())
    print(text)


if __name__ == "__main__":
    main()
