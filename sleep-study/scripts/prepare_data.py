"""Download the recordings from PhysioNet (no account needed), verify them, and build the three splits."""
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _common import load_config, parser

from sleepfusion.data import prepare, sha256


def main():
    p = parser(__doc__)
    p.add_argument("--raw", default=None, help="folder that holds, or will hold, the recordings (3.8 GB)")
    args = p.parse_args()
    cfg = load_config(args)
    raw = Path(args.raw or Path(args.data) / "raw")
    raw.mkdir(parents=True, exist_ok=True)
    base = cfg["source"]["base_url"]
    sums = raw / "SHA256SUMS.txt"
    if not sums.exists():
        urllib.request.urlretrieve(base + sums.name, sums)
    listed = dict(reversed(line.split(maxsplit=1)) for line in sums.read_text().splitlines() if "/SC4" in line)
    nights = {}
    for name in sorted(listed):
        nights.setdefault(re.search(r"SC4(\d\d)", name).group(1), {}).setdefault(name.split("/")[-1][:6], []).append(name)
    chosen = {person: sorted(by_night.items())[0][1] for person, by_night in nights.items()}

    def fetch(name):
        path = raw / name.split("/")[-1]
        if not path.exists():
            urllib.request.urlretrieve(base + name, path)
        if sha256(path) != listed[name]:
            raise ValueError(f"{path} does not match its published checksum. Delete it and try again.")
        return path

    files, ages = {}, {}
    with ThreadPoolExecutor(4) as pool:
        for person, names in chosen.items():
            paths = list(pool.map(fetch, sorted(names)))
            files[person] = (next(x for x in paths if "PSG" in x.name), next(x for x in paths if "Hypnogram" in x.name))
            with open(files[person][0], "rb") as f:  # the patient line of the file header, e.g. "X F X Female_33yr"
                ages[person] = int(re.search(rb"(\d+)yr", f.read(88)).group(1))
    out = Path(args.data) / cfg["dataset"]
    where = prepare(files, ages, out, cfg)
    (out / "people.json").write_text(json.dumps({p: {"split": where[p], "age": ages[p], "recording": files[p][0].name}
                                                 for p in sorted(where)}, indent=2))
    print("Checksums match. Data ready in", out)


if __name__ == "__main__":
    main()
