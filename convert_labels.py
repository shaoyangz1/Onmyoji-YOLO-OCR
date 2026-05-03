import json
import pathlib

CLASS_MAP = {"挑战": 0, "自动": 1}

labels = pathlib.Path("data/labels")
for f in sorted(labels.glob("*.json")):
    data = json.loads(f.read_text(encoding="utf-8"))
    w, h = data["imageWidth"], data["imageHeight"]
    lines = []
    for s in data["shapes"]:
        cls = CLASS_MAP.get(s["label"])
        if cls is None:
            print(f"  SKIP unknown label: {s['label']} in {f.name}")
            continue
        xs = [p[0] for p in s["points"]]
        ys = [p[1] for p in s["points"]]
        cx = (min(xs) + max(xs)) / 2 / w
        cy = (min(ys) + max(ys)) / 2 / h
        bw = (max(xs) - min(xs)) / w
        bh = (max(ys) - min(ys)) / h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    f.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{f.name} -> {len(lines)} box(es)")
print("Done.")
