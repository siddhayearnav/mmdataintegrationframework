"""Download the features (if needed), check them, and save them in a compact form."""
from pathlib import Path

from _common import load_config, parser

from msa.data import prepare, sha256


def main():
    args = parser(__doc__).parse_args()
    cfg = load_config(args)
    src, raw = cfg["source"], Path(args.data) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, drive_id in ((src["feature_file"], src["feature_drive_id"]), (src["label_file"], src["label_drive_id"])):
        path = raw / name
        if name == src["feature_file"] and path.exists() and sha256(path) != src["feature_sha256"]:
            path.unlink()  # a broken earlier download
        if not path.exists():
            import gdown
            gdown.download(id=drive_id, output=str(path), quiet=False)
    prepare(raw, Path(args.data) / cfg["dataset"], cfg)
    print("Data ready in", Path(args.data) / cfg["dataset"])


if __name__ == "__main__":
    main()
