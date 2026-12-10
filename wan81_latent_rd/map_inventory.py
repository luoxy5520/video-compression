"""Index the 72 frozen map files prepared by rd_maps.py for fold training."""
from preflight81 import ROOT, read, sha, write


def main():
    records = []
    seen = set()
    for row in read(ROOT / "results/inputs.json"):
        sid, n, k = row["sample"], row["total"], row["step"]
        if n == k:
            continue
        path = ROOT / "results/maps" / sid / f"s{n}_k{k:02}" / "maps.npz"
        key = (sid, n, k)
        if key in seen:
            raise ValueError(f"Duplicate map {key}")
        seen.add(key)
        records.append(dict(sample=sid, n=n, k=k, path=str(path), sha256=sha(path)))
    expected = {(f"sample_{i:04}", n, n*p//100) for i in range(0,29,4)
                for n in (20,30,50) for p in (50,80,90)}
    if seen != expected:
        raise ValueError("Expected eight development samples at the three registered anchors")
    write(ROOT / "results/map_inventory.json", records)


if __name__ == "__main__":
    main()
