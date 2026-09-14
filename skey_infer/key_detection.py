import csv
import glob
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

from .chromanet import ChromaNet
from .config import checkpoint_entry
from .hcqt import VQT, CropCQT

logging.basicConfig(level=logging.INFO)

DEFAULT_CHECKPOINT_PATH = Path(__file__).parent / "models" / checkpoint_entry()["name"]

def default_checkpoint_path() -> Path:
    """Resolve the bundled checkpoint filename from package TOML at runtime."""
    return Path(__file__).parent / "models" / checkpoint_entry()["name"]

key_map = {
    0: "A Major",
    1: "Bb Major",
    2: "B Major",
    3: "C Major",
    4: "C# Major",
    5: "D Major",
    6: "D# Major",
    7: "E Major",
    8: "F Major",
    9: "F# Major",
    10: "G Major",
    11: "G# Major",
    12: "B minor",
    13: "C minor",
    14: "C# minor",
    15: "D minor",
    16: "D# minor",
    17: "E minor",
    18: "F minor",
    19: "F# minor",
    20: "G minor",
    21: "G# minor",
    22: "A minor",
    23: "Bb minor",
}


def yield_audio_paths(paths: List[str]) -> Iterator[Dict[str, Any]]:
    """
    Yields audio file paths in a randomized order.

    Args:
        paths (List[str]): List of audio file paths.

    Returns:
        Iterator[Dict[str, Any]]: An iterator that yields dictionaries containing
        the index and the corresponding audio file path.
    """
    for idx in np.random.permutation(len(paths)):
        yield {"idx": idx, "song_path": paths[idx]}


def load_audio(song_path: str, sr: float, mono: bool = True, normalize: bool = True) -> torch.Tensor:
    """
    Loads an audio file and returns its waveform as a PyTorch tensor.

    Args:
        song_path (str): Path to the audio file.
        sr (float): Sampling rate for the audio file.
        mono (bool, optional): Whether to convert the audio to mono. Defaults to True.
        normalize (bool, optional): Whether to normalize the waveform. Defaults to True.

    Returns:
        torch.Tensor: A tensor containing the audio waveform. If loading fails,
                      returns a tensor of zeros with shape (1, 1).
    """
    if not Path(song_path).exists():
        raise FileNotFoundError(f"File {song_path} not found.")

    try:
        # Loads via soundfile directly rather than torchaudio.load(backend="soundfile"):
        # torchaudio>=2.11 routes that call through torchcodec instead of libsndfile (see
        # this repo's own pyproject.toml history/CHANGELOG for the measured break), so this
        # package now owns the decode step itself instead of depending on torchaudio's
        # backend dispatch. This reproduces torchaudio's own soundfile backend exactly for
        # the arguments this call always used (normalize=True, channels_first=True):
        # torchaudio's soundfile_backend.load() forces dtype="float32" whenever
        # normalize=True (see torchaudio/_backend/soundfile_backend.py), which is exactly
        # what `soundfile.read(..., dtype="float32", always_2d=True)` returns here -- so the
        # two are bit-identical, not merely close (proven in
        # tests/test_loader_parity.py::test_load_audio_matches_golden_fixture).
        data, waveform_sr = sf.read(song_path, dtype="float32", always_2d=True)
        # soundfile returns [time, channel]; torchaudio's convention (channels_first=True,
        # its default and the only mode this project ever used) is [channel, time].
        waveform = torch.from_numpy(data).t()
    except FileNotFoundError:
        raise
    except Exception as e:
        logging.error(f"Failed to load {song_path}: {e}")
        raise ValueError(f"Could not load audio file {song_path}: {e}")

    # Resample if necessary
    if waveform_sr != sr:
        waveform = torchaudio.transforms.Resample(orig_freq=waveform_sr, new_freq=sr)(waveform)

    # Convert to mono if specified
    if mono == True and waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    if normalize:
        max_val = torch.max(torch.abs(waveform))
        if max_val > 0:
            waveform = waveform / max_val

    # logging.info(f"Waveform shape: {waveform.shape}")
    return waveform


class AudioDataset(torch.utils.data.IterableDataset):
    """
    A PyTorch IterableDataset for loading audio files.

    Args:
        paths (List[str]): List of paths to audio files.
        sr (int): Sampling rate for loading audio files.
        device (torch.device): Device to load the audio tensors onto.

    Yields:
        Tuple[torch.Tensor, str]: A tuple containing the audio tensor and the file path.
    """

    def __init__(self, paths: List[str], sr: int, device: torch.device):
        self.paths = paths
        self.sr = sr
        self.device = device

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, str]]:
        for data in yield_audio_paths(self.paths):
            audio = load_audio(data["song_path"], self.sr).to(self.device)
            if torch.max(torch.abs(audio)) > 0:
                yield audio, data["song_path"]


def load_model_components(ckpt: Dict[str, Any], device: torch.device) -> Tuple[VQT, ChromaNet, CropCQT]:
    """
    Loads model components (VQT, ChromaNet, and CropCQT) and initializes them with checkpoint data.

    Args:
        ckpt (Dict[str, Any]): Checkpoint dictionary containing model weights.
        device (torch.device): Device to load the models onto.

    Returns:
        Tuple[VQT, ChromaNet, CropCQT]: Initialized VQT, ChromaNet, and CropCQT components.
    """
    hcqt = VQT(
        harmonics=[1],
        fmin=27.5,
        n_bins=99,
    ).to(device)

    chromanet = ChromaNet(
        n_bins=84,
        n_harmonics=1,
        out_channels=[2, 3, 40, 40, 30, 10, 3],
        kernels=[7, 7, 7, 7, 7, 5, 5],
        temperature=1,
    ).to(device)

    hcqt.load_state_dict({k.replace("hcqt.", ""): v for k, v in ckpt["stone"].items() if "hcqt" in k})

    chromanet.load_state_dict({k.replace("chromanet.", ""): v for k, v in ckpt["stone"].items() if "chromanet" in k})

    hcqt.eval()
    chromanet.eval()
    crop_fn = CropCQT(84)
    return hcqt, chromanet, crop_fn


def infer_key(
    hcqt: VQT,
    chromanet: ChromaNet,
    crop_fn: CropCQT,
    batch: torch.Tensor,
    device: torch.device,
) -> str:
    """
    Infers the musical key of an audio batch using the provided model components.

    Args:
        hcqt (VQT): VQT model component for harmonic constant-Q transform.
        chromanet (ChromaNet): ChromaNet model component for key prediction.
        crop_fn (CropCQT): CropCQT function for cropping the CQT output.
        batch (torch.Tensor): Audio batch tensor.
        device (torch.device): Device to perform inference on.

    Returns:
        str: Predicted musical key as a string. Returns "error" if inference fails.
    """
    new_batch = batch.unsqueeze(0).to(device)
    try:
        with torch.no_grad():
            cropped = crop_fn(hcqt(new_batch), torch.zeros(1).to(device))
            logits = chromanet(cropped)
            return key_map[int(torch.mean(logits, dim=0).argmax())]
    except Exception as e:
        logging.warning(f"Inference failed (likely short audio): {e}")
        return "error"


def load_checkpoint(checkpoint_path: str | Path | None = DEFAULT_CHECKPOINT_PATH) -> Dict[str, Any]:
    """
    Loads a checkpoint file from the specified checkpoint_path.

    Args:
        checkpoint_path (str): Path to the checkpoint file.

    Returns:
        Dict[str, Any]: Loaded checkpoint dictionary.
    """

    if checkpoint_path is None:
        checkpoint_path = DEFAULT_CHECKPOINT_PATH

    logging.info(f"Loading checkpoint from {checkpoint_path}")
    if not os.path.exists(str(checkpoint_path)):
        raise FileNotFoundError(f"Checkpoint file {checkpoint_path} does not exist.")
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def _resolve_device(device: str | None) -> torch.device:
    """
    Validates that an explicitly requested device can actually be honored.

    Args:
        device (str): Requested device string ("cpu", "cuda", "cuda:N", or "auto").

    Raises:
        ValueError: `device` is "mps" (or any "mps:N" variant). Apple MLX/MPS backends are
            permanently out of scope for skey-infer (org canon art. 4b) -- this check is
            unconditional and never consults `torch.backends.mps.is_available()`, so it fires
            the same way whether or not MPS is actually available on this machine.
        RuntimeError: `device` is not "cpu" but CUDA is not available. An explicit device
            request that cannot be honored fails loudly instead of silently running on CPU --
            a caller who asked for "cuda" and got "cpu" back with no error would have no way
            to know inference ran somewhere else than requested.
    """
    if device is not None and (device == "mps" or device.startswith("mps:")):
        raise ValueError(
            "Device 'mps' is not supported by skey-infer. Apple MLX/MPS backends are "
            "permanently out of scope for this project (org canon art. 4b). Supported "
            "devices: 'cuda', 'cuda:N', 'cpu', or 'auto'."
        )
    if device is None:
        return torch.device("cpu")
    if device == "auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        return torch.device("cpu")
    if device == "cpu": return torch.device("cpu")
    if not isinstance(device, str) or not device.startswith("cuda"): raise ValueError("device must be None, 'auto', 'cpu', 'cuda', or 'cuda:N'")
    suffix = device[4:]
    if suffix and (not suffix.startswith(":") or not suffix[1:].isdigit()): raise ValueError("invalid CUDA device")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA was explicitly requested but is unavailable")
    if suffix and int(suffix[1:]) >= torch.cuda.device_count(): raise RuntimeError("CUDA device index is unavailable")
    return torch.device(device)


class KeySession:
    """
    A load-once inference session: the checkpoint and model components are loaded a single
    time for a given device, then reused across any number of detect() calls.

    This is the API for callers that keep a process resident and detect keys repeatedly
    (e.g. a long-running provider service). The one-shot detect_key() below remains the
    convenience path: it creates a throwaway session per call, so it still pays a full
    checkpoint + component load every time -- exactly the behavior it always had.

    Usage:
        session = KeySession(device="cpu").load()
        key = session.detect("song.wav")   # no reload
        key = session.detect("other.wav")  # no reload
        session.release()                  # drop model references

    Also usable as a context manager (load on enter, release on exit).
    """

    def __init__(self, device: str = "cpu", ckpt_path: str | Path | None = DEFAULT_CHECKPOINT_PATH):
        """
        Args:
            device (str, optional): Device to perform inference on ("cpu", "cuda", "cuda:N",
                or "auto"). Defaults to "cpu". "mps" is rejected (org canon art. 4b).
            ckpt_path (str | Path | None, optional): Path to the model checkpoint file.
                None selects the bundled default checkpoint.

        Raises:
            ValueError: `device` is "mps" (permanently unsupported) or otherwise invalid.
            RuntimeError: `device` is not "cpu" but CUDA is not available -- the same
                fail-loudly device check detect_key() enforces, applied at construction so
                a session can never exist on an unhonorable device.
        """
        self.device = _resolve_device(device)
        self.ckpt_path = ckpt_path if ckpt_path is not None else default_checkpoint_path()
        self.sr: int | None = None
        self._hcqt: VQT | None = None
        self._chromanet: ChromaNet | None = None
        self._crop_fn: CropCQT | None = None
        self._state = "unloaded"

    @property
    def status(self): return self._state

    @property
    def loaded(self) -> bool:
        """Whether the model components are currently resident in memory."""
        return self._chromanet is not None

    def load(self) -> "KeySession":
        """
        Loads the checkpoint and model components onto the session's device. Idempotent:
        calling load() on an already-loaded session is a no-op.

        Returns:
            KeySession: This session, so construction and loading chain in one expression.
        """
        if self._state == "closed": raise RuntimeError("KeySession is closed")
        if not self.loaded:
            try:
                ckpt = load_checkpoint(self.ckpt_path)
                self.sr = ckpt["audio"]["sr"]
                self._hcqt, self._chromanet, self._crop_fn = load_model_components(ckpt, self.device)
                self._state = "ready"
            except Exception:
                self._state = "failed"; raise
        return self

    def detect(self, audio_path: str) -> str:
        """
        Infers the musical key of one audio file using the preloaded components.

        Args:
            audio_path (str): Path to the audio file.

        Returns:
            str: Predicted musical key (identical to the one-shot detect_key() result for
                the same file, device, and checkpoint). Returns "error" if inference fails
                (e.g. unusably short audio), matching infer_key()'s own sentinel.

        Raises:
            RuntimeError: The session is not loaded (load() never called, or release()
                already dropped the components).
        """
        if self._state == "closed": raise RuntimeError("KeySession is closed")
        if not self.loaded:
            raise RuntimeError("KeySession is not loaded: call load() before detect().")
        return infer_key(
            self._hcqt,
            self._chromanet,
            self._crop_fn,
            load_audio(audio_path, self.sr).to(self.device),
            self.device,
        )

    def release(self) -> None:
        """
        Drops the model-component references so they can be garbage-collected. The session
        can be reloaded afterwards with load().
        """
        self._hcqt = None
        self._chromanet = None
        self._crop_fn = None
        if self._state != "closed": self._state = "released"

    def close(self):
        if self._state != "closed": self.release(); self._state = "closed"

    def cache_info(self):
        path = Path(self.ckpt_path)
        return {"path": str(path), "exists": path.exists(), "bundled": path == DEFAULT_CHECKPOINT_PATH, "cached": False}

    def __enter__(self) -> "KeySession":
        return self.load()

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def detect_key(
    audio_path: str,
    extension: str = "wav",
    device: str = "cpu",
    ckpt_path: str | Path | None = DEFAULT_CHECKPOINT_PATH,
    cli: bool = False,
) -> list[str] | None:
    """
    Detects the musical key of audio files using a pre-trained model.

    This is the one-shot convenience path: it creates a throwaway KeySession per call, so
    every call pays a full checkpoint + component load. Callers that detect keys repeatedly
    from a resident process should hold a KeySession instead.

    Args:
        ckpt_path (str): Path to the model checkpoint file.
        audio_path (str): Path to the audio file or directory containing audio files.
        extension (str, optional): File extension of audio files to process. No need to pass this argument when audio_path is a single audio file. Defaults to "wav".
        device (str, optional): Device to perform inference on ("cpu", "cuda", "cuda:N", or "auto"). Defaults to "cpu". "mps" is rejected (org canon art. 4b).
        cli (bool, optional): If True, prints results to console. If False, returns results. Defaults to False.

    Returns:
        list[str] | None: List of predicted keys for the audio files. Returns None if no audio files are found.

    Raises:
        ValueError: `device` is "mps" (permanently unsupported) or otherwise invalid.
        RuntimeError: `device` is not "cpu" but CUDA is not available. An explicit device
            request that cannot be honored fails loudly instead of silently running on CPU --
            a caller who asked for "cuda" and got "cpu" back with no error would have no way
            to know inference ran somewhere else than requested.
    """
    session = KeySession(device=device, ckpt_path=ckpt_path).load()

    # Determine if input is a single file or a directory
    audio_files = (
        [audio_path]
        if os.path.isfile(audio_path)
        else glob.glob(os.path.join(audio_path, f"**/*.{extension}"), recursive=True)
    )

    if len(audio_files) == 0:
        raise FileNotFoundError(f"No audio files found in {audio_path}.")

    logging.info(f"\n🔑 Computing key for {len(audio_files)} audio files on {session.device}...\n")

    results = [session.detect(path) for path in tqdm(audio_files, desc="Processing")]

    if len(audio_files) == 1:
        print(f"\n✅ Predicted key for {audio_files[0]}: {results[0]}\n")
    else:
        out_dir = os.path.join(audio_path, "prediction")
        os.makedirs(out_dir, exist_ok=True)
        out_csv_path = os.path.join(out_dir, "predictions.csv")

        # Save results to a CSV file
        with open(out_csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Audio File", "Predicted Key"])
            for i, key in enumerate(results):
                writer.writerow([audio_files[i], key])
        print(f"\n✅ Predictions saved to: {out_csv_path}\n")

    if not cli:
        return results
