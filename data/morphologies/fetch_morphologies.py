"""Download the reconstructions listed in morphologies.csv from NeuroMorpho.Org, check them and copy them to the folders the programs read."""
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))      # the repository
sys.path.insert(0, ROOT)
from revcore.protocol import catalog, swc_digest


def fetch(url):
    for k in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
        except OSError as e:
            err = e; time.sleep(3 * (k + 1))
    raise err


def main():
    bad = 0
    for r in catalog().values():
        targets = [os.path.join(ROOT, s, "neuron_morphologies", r["folder"], r["file"]) for s in r["programs"].split()]
        ok = lambda b: swc_digest(b) == r["sha256"]
        if all(os.path.exists(t) and ok(open(t, "rb").read()) for t in targets):
            print("present ", r["file"]); continue
        data = fetch(r["url"])
        if not ok(data):
            print("CHECKSUM", r["file"], "differs from the file used in the paper; not installed"); bad += 1; continue
        for t in targets:
            os.makedirs(os.path.dirname(t), exist_ok=True)
            with open(t, "wb") as f:
                f.write(data)
        print("fetched ", r["file"])
    return bad


if __name__ == "__main__":
    sys.exit(main())
