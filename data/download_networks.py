"""Download the 28 public networks listed in data/networks.csv into data/real/ and check their edge lists.

The networks are not redistributed with this repository; each is fetched unchanged from the Netzschleuder repository.
Each network keeps its own license and citation (column `citation`; see also the network's page on the repository).
The check is the SHA-256 of the edge list inside each archive (`edges.csv`, the only member the code reads; column
`edges_sha256`), because the repository rebuilds its archives and the hash of the archive file itself changes.
Usage: python data/download_networks.py [--only key1 key2 ...] [--out DIR]
"""
import argparse, csv, hashlib, os, sys, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def edges_sha256(p):
    with zipfile.ZipFile(p) as z:
        return hashlib.sha256(z.read("edges.csv")).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--out", default=str(HERE / "real"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bad = []
    for row in csv.DictReader(open(HERE / "networks.csv")):
        if a.only and row["key"] not in a.only:
            continue
        dst = out / f"{row['key']}.zip"
        try:
            if not dst.exists():
                print("downloading", row["url"])
                tmp = dst.with_name(dst.name + ".part")
                urllib.request.urlretrieve(row["url"], tmp); os.replace(tmp, dst)
            msg = "ok" if edges_sha256(dst) == row["edges_sha256"] else "SHA-256 MISMATCH (edges.csv)"
        except Exception as e:
            msg = f"FAILED ({type(e).__name__}: {e})"
        print(f"{row['key']:45s} {msg}")
        if msg != "ok":
            bad.append(row["key"])
    if bad:
        print(f"{len(bad)} network(s) not verified: {' '.join(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
