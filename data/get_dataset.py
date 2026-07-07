"""Fetch the tiny-Shakespeare corpus used to train tiny_gpt.

Same dataset Karpathy uses in the nanoGPT / "Let's build GPT" walkthrough --
~1MB of plain text, small enough to overfit on a laptop CPU in minutes,
which is the point: Phase 1 is about watching the loss curve move, not
about training something useful.

Falls back to a small bundled excerpt if you're offline, so the rest of
the pipeline (tokenizer, training loop, generation) still runs end to end.
"""

from __future__ import annotations

import pathlib

import requests

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT_PATH = pathlib.Path(__file__).parent / "input.txt"

FALLBACK_TEXT = """\
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.
""" * 200  # repeat so there's enough text to form a few training batches


def main() -> None:
    if OUT_PATH.exists():
        print(f"Already have {OUT_PATH} ({OUT_PATH.stat().st_size} bytes) -- skipping download.")
        return
    try:
        resp = requests.get(URL, timeout=10)
        resp.raise_for_status()
        OUT_PATH.write_text(resp.text)
        print(f"Downloaded {len(resp.text)} chars to {OUT_PATH}")
    except requests.RequestException as e:
        print(f"Download failed ({e}); writing bundled fallback text instead.")
        OUT_PATH.write_text(FALLBACK_TEXT)


if __name__ == "__main__":
    main()
