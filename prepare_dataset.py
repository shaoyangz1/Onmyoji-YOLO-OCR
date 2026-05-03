import pathlib
import random
import shutil

random.seed(42)

SRC_IMAGES = pathlib.Path("data/raw")
SRC_LABELS = pathlib.Path("data/labels")
DATASET = pathlib.Path("data/dataset")
OLD_CLS = 21
NEW_CLS = 0

for split in ("train", "val"):
    (DATASET / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATASET / "labels" / split).mkdir(parents=True, exist_ok=True)

images = sorted(SRC_IMAGES.glob("*.png"))
random.shuffle(images)
cut = int(len(images) * 0.8)
splits = {"train": images[:cut], "val": images[cut:]}

for split, imgs in splits.items():
    for img in imgs:
        shutil.copy(img, DATASET / "images" / split / img.name)
        txt = SRC_LABELS / img.with_suffix(".txt").name
        if txt.exists():
            lines = []
            for line in txt.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    parts[0] = str(NEW_CLS) if int(parts[0]) == OLD_CLS else parts[0]
                    lines.append(" ".join(parts))
            (DATASET / "labels" / split / txt.name).write_text(
                "\n".join(lines), encoding="utf-8"
            )

yaml = DATASET / "dataset.yaml"
yaml.write_text(
    f"path: {DATASET.resolve()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "nc: 2\n"
    "names:\n"
    "  0: challenge\n"
    "  1: auto\n",
    encoding="utf-8",
)
print(f"Train: {len(splits['train'])}, Val: {len(splits['val'])}")
print(f"Dataset ready at {DATASET.resolve()}")
