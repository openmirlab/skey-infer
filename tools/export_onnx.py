"""Export S-KEY's complete audio-to-probability graph after independent parity gates.

Reads: the package checkpoint/config/ordinary component loader; torch, numpy,
onnx and onnxruntime (tool dependencies only). Writes one accepted ONNX file;
failed export or verification leaves an existing destination untouched.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from skey_infer.config import checkpoint_entry
from skey_infer.key_detection import (
    default_checkpoint_path,
    key_map,
    load_audio,
    load_checkpoint,
    load_model_components,
)

PROBABILITY_TOLERANCE = 1e-4
SAMPLE_RATE = 22050
MUSIC_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "nocturne_n02_in_e-flat_major.mp3"
MUSIC_SHA256 = "17773c7cef3dd3eadba0a1487fcf7bfa00d2ff46c2a44fe408a46a0c5ceff953"
KNOWN_LIMIT = (
    "Pure-tone chords can exceed the 1e-4 probability tolerance because VQT lowpass "
    "convolution accumulation differs between PyTorch and ONNX Runtime. Acceptance "
    "covers the retained short music excerpts, not arbitrary audio. Additional inputs "
    "must independently pass the same gate; known-limit signals are refused."
)


def music_fixtures():
    """Required source-only music baselines through the ordinary decoder/resampler."""
    if not MUSIC_FIXTURE.is_file():
        raise FileNotFoundError("Required baseline music fixture missing; run from a complete source checkout")
    if hashlib.sha256(MUSIC_FIXTURE.read_bytes()).hexdigest() != MUSIC_SHA256:
        raise ValueError("Required baseline music fixture SHA-256 mismatch")
    audio = load_audio(str(MUSIC_FIXTURE), SAMPLE_RATE).reshape(1, -1).numpy()
    if audio.shape[1] < SAMPLE_RATE * 30:
        raise ValueError("Baseline music must contain at least 30 seconds")
    for seconds in (10, 30):
        yield f"nocturne-first-{seconds}s", np.ascontiguousarray(audio[:, :SAMPLE_RATE * seconds])


def source_identity():
    """Identify the source checkout; copied source trees may not retain Git metadata."""
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "note": "Git source identity unavailable"}


class Full(torch.nn.Module):
    """The ordinary pipeline, with no export modifications in the reference copy."""

    def __init__(self, components):
        super().__init__()
        self.hcqt, self.net, self.crop = components

    def forward(self, audio):
        return self.net(self.crop(self.hcqt(audio.unsqueeze(0)), torch.zeros(1)))


def layer_norm_all(x, _shape, eps=1e-5):
    """Non-affine layer_norm(x, x.shape[1:]) for this fixed four-dimensional graph."""
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=(1, 2, 3), keepdim=True)
    return (x - mean) / torch.sqrt(variance + eps)


class TimeMean(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=3, keepdim=True)


def make_pipeline(checkpoint, *, for_export=False):
    pipeline = Full(load_model_components(checkpoint, torch.device("cpu"))).eval()
    if for_export:
        changed = 0
        for module in pipeline.net.modules():
            if getattr(module, "norm", None) is torch.nn.functional.layer_norm:
                module.norm = layer_norm_all
                changed += 1
        if changed != 14 or tuple(pipeline.net.global_average_pool.output_size) != (12, 1):
            raise ValueError("The pinned S-KEY graph changed; review its export rewrites")
        if pipeline.net.octave_pool.bins_per_octave != 12:
            raise ValueError("Time-only averaging requires the preceding 12-bin octave pool")
        pipeline.net.global_average_pool = TimeMean()
    return pipeline


def generated_fixtures():
    """Retained known-limit refusal fixtures; these are not acceptance baselines."""
    for seconds, root in ((4, 220.0), (8, 261.625565), (13, 329.627557)):
        t = np.arange(SAMPLE_RATE * seconds, dtype=np.float64) / SAMPLE_RATE
        envelope = 0.4 + 0.6 * np.exp(-5 * (t % 0.5))
        audio = envelope * sum(np.sin(2 * np.pi * root * ratio * t) for ratio in (1, 1.25, 1.5)) / 3
        yield f"generated-chord-{seconds}s", audio.astype(np.float32)[None, :]


def validate_probabilities(reference, actual):
    """Fail closed on invalid output, numeric drift, or a changed discrete key."""
    if reference.shape != (1, 24) or actual.shape != (1, 24) or actual.dtype != np.float32:
        raise ValueError("Expected float32 probabilities with shape [1, 24]")
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("Non-finite probabilities")
    if np.any(actual < 0) or not np.allclose(actual.sum(axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Output is not a probability distribution")
    difference = float(np.max(np.abs(reference - actual)))
    if difference > PROBABILITY_TOLERANCE or int(reference.argmax()) != int(actual.argmax()):
        raise ValueError(f"Unpatched reference comparison failed: max difference {difference:.9g}")
    return difference


def verify_graph(path, reference, fixtures):
    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(graph)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
        raise ValueError("S-KEY must be a self-contained ONNX file")
    if [(x.domain, x.version) for x in graph.opset_import] != [("", 17)]:
        raise ValueError("Expected ONNX opset 17")
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(torch.get_num_threads(), 4)
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != "audio" or inputs[0].shape != [1, "samples"]:
        raise ValueError("Expected dynamic float32 audio[1, samples]")
    if inputs[0].type != "tensor(float)" or len(outputs) != 1 or outputs[0].name != "probs":
        raise ValueError("Unexpected ONNX input/output contract")
    results = []
    for name, audio in fixtures:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[0] != 1 or not audio.shape[1] or not np.isfinite(audio).all():
            raise ValueError(f"Invalid mono input fixture: {name}")
        with torch.inference_mode():
            expected = reference(torch.from_numpy(audio)).numpy()
        got = session.run(["probs"], {"audio": audio})[0]
        difference = validate_probabilities(expected, got)
        results.append(
            {
                "fixture": name,
                "samples": audio.shape[1],
                "input_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
                "max_abs_probability_difference": difference,
                "key_index": int(got.argmax()),
                "key": key_map[int(got.argmax())],
                "argmax_equal": True,
            }
        )
    if len({r["samples"] for r in results}) < 2:
        raise ValueError("Dynamic-length verification requires at least two distinct lengths")
    return results


def export_verified(output, audio_paths=()):
    """Publish only after comparison to a separately loaded, unmodified pipeline."""
    import onnx
    import onnxruntime

    output = Path(output)
    if output.is_symlink() or output.is_dir():
        raise ValueError("Output must be a regular file path, not a symlink/directory")
    checkpoint_path = default_checkpoint_path()
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if checkpoint_hash != checkpoint_entry()["sha256"]:
        raise ValueError("Bundled checkpoint does not match its pinned SHA-256")
    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint["audio"]["sr"] != SAMPLE_RATE:
        raise ValueError("The stable audio contract requires 22050 Hz")
    reference = make_pipeline(checkpoint)
    candidate = make_pipeline(checkpoint, for_export=True)
    fixtures = list(music_fixtures())
    additional_sources = []
    for path in audio_paths:
        fixtures.append((Path(path).name, load_audio(str(path), SAMPLE_RATE).reshape(1, -1).numpy()))
        additional_sources.append({"file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        generator = torch.Generator().manual_seed(20261203)
        example = torch.randn(1, SAMPLE_RATE * 30, generator=generator) * 0.1
        with torch.no_grad():
            torch.onnx.export(
                candidate,
                (example,),
                str(staged),
                input_names=["audio"],
                output_names=["probs"],
                dynamic_axes={"audio": {1: "samples"}},
                opset_version=17,
                dynamo=False,
            )
        comparisons = verify_graph(staged, reference, fixtures)
        receipt = {
            "file": output.name,
            "bytes": staged.stat().st_size,
            "sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
            "checkpoint_sha256": checkpoint_hash,
            "sample_rate": SAMPLE_RATE,
            "key_order": [key_map[i] for i in range(24)],
            "opset": 17,
            "dynamo": False,
            "rewritten_layer_norm_modules": 14,
            "rewrites": [
                "non-affine layer norm over dimensions 1,2,3; epsilon 1e-5",
                "12-bin octave pool followed by time mean instead of AdaptiveAvgPool2d((12,1))",
            ],
            "source": source_identity(),
            "acceptance": {
                "domain": "short music excerpts, with additional supplied audio required to pass",
                "probability_tolerance": PROBABILITY_TOLERANCE,
                "known_limit": KNOWN_LIMIT,
                "baseline": {
                    "file": str(MUSIC_FIXTURE.relative_to(MUSIC_FIXTURE.parents[1])),
                    "source_sha256": MUSIC_SHA256,
                    "start_sample": 0,
                    "durations_seconds": [10, 30],
                    "provenance": "existing upstream test fixture introduced at 214758b9178f26abe7c5212d3122f8412d8cd2e3; recording rights unspecified",
                },
                "additional_sources": additional_sources,
            },
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": onnxruntime.__version__,
                **{name: importlib.metadata.version(name) for name in ("numpy", "nnAudio", "soundfile", "torchaudio")},
                "libsndfile": __import__("soundfile").__libsndfile_version__,
            },
            "comparisons": comparisons,
            "cpu_threads": torch.get_num_threads(),
            "platform": platform.platform(),
            "reference": "fresh unpatched load_model_components(checkpoint, cpu)",
        }
        os.replace(staged, output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "audio", nargs="*", type=Path, help="Additional audio decoded with the unchanged package loader"
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    with contextlib.redirect_stdout(sys.stderr):
        receipt = export_verified(args.output, args.audio)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
