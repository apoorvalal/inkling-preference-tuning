"""Download and verify the immutable inputs for the Inkling experiment."""

import argparse
import hashlib

import dataset
from locations import DISTILBERT, DOLLY, INKLING, MODERN

# Only the files consumed by these scripts. HH has its own file-level manifest.
SOURCES = [
    (
        "model",
        "thinkingmachines/Inkling-2-Mini-Base",
        "b733a3f3232b24bf3f8015d80ca16705d972d40a",
        INKLING,
        {
            "model-00001-of-00001.safetensors": "7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0",
            "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
            "config.json": "cd497f62c2e3f94a5a4ae325f6bb2bce538e5649b868301a75d803693644a17a",
            "generation_config.json": "6068fba873353838de0c45c625c0d97709425088f6e23cb29f960c599039710d",
        },
    ),
    (
        "model",
        "answerdotai/ModernBERT-base",
        "8949b909ec900327062f0ebf497f51aef5e6f0c8",
        MODERN / "base",
        {
            "config.json": None,
            "model.safetensors": "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9",
        },
    ),
    (
        "model",
        "answerdotai/ModernBERT-large",
        "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13",
        MODERN / "large",
        {
            "config.json": None,
            "model.safetensors": "44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f",
            "tokenizer.json": "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1",
        },
    ),
    (
        "model",
        "distilbert/distilbert-base-uncased",
        "12040accade4e8a0f71eabdb258fecc2e7e948be",
        DISTILBERT,
        {
            "config.json": None,
            "tokenizer_config.json": None,
            "tokenizer.json": None,
            "vocab.txt": None,
            "model.safetensors": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
        },
    ),
    (
        "dataset",
        "databricks/databricks-dolly-15k",
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        DOLLY.parent,
        {
            DOLLY.name: "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
        },
    ),
]


def main(offline):
    if not offline:
        from huggingface_hub import hf_hub_download
    for kind, repo, rev, folder, files in SOURCES:
        for name, expected in files.items():
            path = folder / name
            if not offline:
                hf_hub_download(
                    repo_id=repo,
                    repo_type=kind,
                    filename=name,
                    revision=rev,
                    local_dir=folder,
                )
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
            if expected:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"Unexpected contents of {path}")
        print("Verified", repo, flush=True)
    dataset.main(offline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Only verify existing inputs"
    )
    main(parser.parse_args().offline)
