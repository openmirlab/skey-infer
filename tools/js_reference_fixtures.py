"""Generate source-only piano PCM and fresh unpatched references for JS verification.

Reads the existing tracked source fixture and native checkpoint/components. Writes
only the explicitly requested local JSON; the recording is not repackaged.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import torch

from skey_infer.key_detection import default_checkpoint_path, load_audio, load_checkpoint, load_model_components

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    audio = load_audio(str(ROOT / "tests/nocturne_n02_in_e-flat_major.mp3"), 22050).reshape(1, -1)
    hcqt, net, crop = load_model_components(load_checkpoint(default_checkpoint_path()), torch.device("cpu"))
    cases = []
    for seconds in (10, 30):
        samples = audio[:, : 22050 * seconds].contiguous()
        with torch.inference_mode():
            probs = net(crop(hcqt(samples.unsqueeze(0)), torch.zeros(1))).numpy()[0]
        raw = samples.numpy().astype("<f4").tobytes()
        cases.append(
            {
                "name": f"nocturne-first-{seconds}s",
                "samples": samples.shape[1],
                "audio": base64.b64encode(raw).decode(),
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "probs": probs.tolist(),
                "keyIndex": int(probs.argmax()),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"sampleRate": 22050, "reference": "fresh unpatched load_model_components", "cases": cases}, separators=(",", ":")) + "\n")
    print(f"Wrote {len(cases)} source-only music/reference cases to {args.output}")


if __name__ == "__main__":
    main()
