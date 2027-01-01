import re
import json
import urllib.request
import pathlib
from concurrent.futures import ThreadPoolExecutor

from damaged import SLEEP_STUDY  # also makes sleepfusion importable
import yaml
from sleepfusion.data import assign_people, sha256

cfg = yaml.safe_load(open(SLEEP_STUDY / "configs/sleep.yaml"))
base = cfg["source"]["base_url"]
raw = pathlib.Path("raw")
raw.mkdir(exist_ok=True)
s = urllib.request.urlopen(base + "SHA256SUMS.txt").read().decode()
listed = {l.split(maxsplit=1)[1]: l.split(maxsplit=1)[0] for l in s.splitlines() if "/SC4" in l}
nights = {}
for n in sorted(listed):
    nights.setdefault(re.search(r"SC4(\d\d)", n).group(1), {}).setdefault(n.split("/")[-1][:6], []).append(n)


def age(p):
    n = [x for x in sorted(nights[p].items())[0][1] if "PSG" in x][0]
    r = urllib.request.Request(base + n, headers={"Range": "bytes=0-255"})
    return p, int(re.search(rb"(\d+)yr", urllib.request.urlopen(r).read(88)).group(1))


with ThreadPoolExecutor(8) as ex:
    ages = dict(ex.map(age, nights))
where = assign_people(ages, cfg)


def fetch(n):
    p = raw / n.split("/")[-1]
    if not p.exists():
        urllib.request.urlretrieve(base + n, p)
    assert sha256(p) == listed[n]
    return p


todo = []
for p in where:
    if where[p] == "test":
        continue
    k = sorted(nights[p])
    todo += nights[p][k[0]]
    if where[p] == "valid" and len(k) > 1:
        todo += nights[p][k[1]]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(fetch, todo))
json.dump(
    {
        "where": where,
        "ages": ages,
        "nights": {
            p: {k: [x.split("/")[-1] for x in v] for k, v in nights[p].items()} for p in where if where[p] != "test"
        },
    },
    open("people.json", "w"),
)
from collections import Counter

print(Counter(where.values()), len(todo), [(p, len(nights[p])) for p in where if where[p] == "valid"])
