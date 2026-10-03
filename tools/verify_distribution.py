"""Verify the installed distribution rather than an editable source checkout.

Run with an isolated Python after installing a wheel built from its sdist.
Reads: installed package metadata, public facade, and checkpoint resources.
"""

from importlib import metadata
from pathlib import Path


def main() -> None:
    import skey_infer as package
    from skey_infer.config import checkpoint_entry

    package_root = Path(package.__file__).resolve().parent
    checkout = Path(__file__).resolve().parents[1]
    assert not package_root.is_relative_to(checkout / "skey_infer"), package_root
    assert package.__version__ == metadata.version("skey-infer")
    assert (package_root / "config" / "checkpoints.toml").is_file()
    entry = checkpoint_entry()
    checkpoint = package_root / "models" / entry["name"]
    assert checkpoint.is_file() and checkpoint.stat().st_size > 0, checkpoint
    assert callable(package.detect_key)
    session = package.KeySession(device="cpu")
    session.close()
    print(f"Verified installed {package.__name__} {package.__version__}: {package_root}")


if __name__ == "__main__":
    main()
