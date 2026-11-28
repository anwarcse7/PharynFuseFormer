"""Inventory original images and freeze an auditable holdout and development folds."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split

FIELDS = ("image_id", "path", "label", "source_id", "patient_id", "kind")
STATE = ("split", "fold")
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if len(reader.fieldnames or []) != len(set(reader.fieldnames or [])):
            raise ValueError("Duplicate column names")
        return list(reader)


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False,
                                     encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def image_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected a relative path within the image root")
    dest = (Path(root) / path).resolve()
    if not dest.is_relative_to(Path(root).resolve()):
        raise ValueError("Image path escapes the root")
    return dest


def audit(root, rows, allow_image_level=False):
    if not rows:
        raise ValueError("Manifest is empty")
    seen = defaultdict(set)
    result = []
    for row in rows:
        if any(row.get(k) is None for k in FIELDS):
            raise ValueError(f"Required columns are {FIELDS}")
        r = {k: row[k].strip() for k in FIELDS}
        if any(not r[k] for k in ("image_id", "source_id", "path")):
            raise ValueError("Missing ID or path")
        if r["label"] not in ("0", "1") or r["kind"] != "original":
            raise ValueError("Use verified original images with labels 0/1")
        if not r["patient_id"] and not allow_image_level:
            raise ValueError("Missing patient ID; opt into source/image-level evaluation explicitly")
        raw = image_path(root, r["path"]).read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError("Expected one image frame")
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            pixels = digest(str(rgb.size).encode() + rgb.tobytes())
        r["sha256"] = digest(raw)
        for field, value in (("image_id", r["image_id"]), ("pixels", pixels)):
            if value in seen[field]:
                raise ValueError(f"Duplicate {field} at {r['image_id']}")
            seen[field].add(value)
        if row.get("sha256") and row["sha256"] != r["sha256"]:
            raise ValueError(f"Changed image at {r['image_id']}")
        r.update({k: row[k].strip() for k in STATE if k in row})
        result.append(r)
    return sorted(result, key=lambda r: r["image_id"])


def groups(rows):
    # Join all records connected by EITHER patient ID or common source.
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    first = {}
    for i, r in enumerate(rows):
        for field in ("source_id", "patient_id"):
            value = r[field]
            if value:
                other = first.setdefault((field, value), i)
                parents[root(i)] = root(other)
    return np.array([root(i) for i in range(len(rows))])


def validate_plan(rows, folds):
    if folds < 2:
        raise ValueError("At least two development folds required")
    states = set()
    by_group = {}
    for r, g in zip(rows, groups(rows)):
        state = (r.get("split"), r.get("fold"))
        if state != ("test", "-1") and state not in {("dev", str(i)) for i in range(folds)}:
            raise ValueError(f"Invalid split/fold {state}")
        if by_group.setdefault(g, state) != state:
            raise ValueError("Related source or patient crosses partitions")
        states.add((*state, r["label"]))
    partitions = [("test", "-1")] + [("dev", str(i)) for i in range(folds)]
    if any((*s, y) not in states for s in partitions for y in ("0", "1")):
        raise ValueError("Every validation fold and holdout must contain both classes")


def holdout_indices(y, g, count, seed):
    idx = np.arange(len(y))
    if len(set(g)) == len(g):
        return train_test_split(idx, test_size=count, random_state=seed, stratify=y)
    n_groups = len(set(g))
    if n_groups < 3:
        raise ValueError("Insufficient independent groups")
    target = y.mean()
    splitter = GroupShuffleSplit(n_splits=512, test_size=max(1, min(n_groups-1, round(n_groups*count/len(y)))),
                                 random_state=seed)
    options = ((tr, te) for tr, te in splitter.split(idx, y, g)
               if len(set(y[te])) == len(set(y[tr])) == 2)
    best = min(options, key=lambda pair: (abs(len(pair[1])-count),
               abs(y[pair[1]].mean()-target)), default=None)
    if best is None:
        raise ValueError("Could not form a two-class group holdout")
    return best


def assign(rows, folds=5, count=33, seed=42):
    rows = sorted((dict(r) for r in rows), key=lambda r: r["image_id"])
    if any("fold" in r for r in rows):
        validate_plan(rows, folds)
        return rows
    y = np.array([int(r["label"]) for r in rows])
    g = groups(rows)
    if any("split" in r for r in rows):
        if any(r.get("split") not in ("dev", "test") for r in rows):
            raise ValueError("Incomplete source split")
        dev = np.array([i for i, r in enumerate(rows) if r["split"] == "dev"], int)
        test = np.array([i for i, r in enumerate(rows) if r["split"] == "test"], int)
    else:
        if not 1 < count < len(y)-1:
            raise ValueError("Choose a holdout count compatible with the available cohort")
        dev, test = holdout_indices(y, g, count, seed)
    for i in test:
        rows[i].update(split="test", fold="-1")
    if len(set(g[dev])) != len(dev):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        splits = cv.split(dev, y[dev], g[dev])
    else:
        splits = StratifiedKFold(folds, shuffle=True, random_state=seed).split(dev, y[dev])
    for f, (_, val) in enumerate(splits):
        for i in dev[val]:
            rows[i].update(split="dev", fold=str(f))
    validate_plan(rows, folds)
    return rows


def review_pairs(root, rows, limit=4):
    # dHash is a triage tool; inspect candidates locally and resolve provenance.
    fingerprints = []
    for r in rows:
        with Image.open(image_path(root, r["path"])) as im:
            gray = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((9, 8)))
        h = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
        fingerprints.append((r["image_id"], h))
    for (a, x), (b, y) in itertools.combinations(fingerprints, 2):
        distance = (x ^ y).bit_count()
        if distance <= limit:
            yield {"first": a, "second": b, "distance": distance}


def inventory(root, negative, positive):
    rows = []
    for label, folder in enumerate((negative, positive)):
        parent = image_path(root, folder)
        files = sorted(p for p in parent.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not files:
            raise ValueError(f"Empty class directory: {folder}")
        for p in files:
            rel = p.relative_to(root.resolve()).as_posix()
            key = digest(rel.encode())[:20]
            rows.append(dict(image_id=key, path=rel, label=str(label), source_id=key,
                             patient_id="", kind="unreviewed"))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="cmd", required=True)
    inv = cmds.add_parser("inventory")
    inv.add_argument("--negative", required=True, help="Relative folder for healthy originals")
    inv.add_argument("--positive", required=True, help="Relative folder for pharyngitis originals")
    plan = cmds.add_parser("plan")
    plan.add_argument("--manifest", type=Path, required=True)
    plan.add_argument("--test-count", type=int, default=33)
    plan.add_argument("--folds", type=int, default=5)
    plan.add_argument("--seed", type=int, default=42)
    plan.add_argument("--allow-image-level", action="store_true")
    for cmd in (inv, plan):
        cmd.add_argument("--root", required=True, type=Path)
        cmd.add_argument("--out", required=True, type=Path)
    a = cli.parse_args()
    if a.out.exists():
        cli.error("Choose a new output location to preserve existing records")
    if a.cmd == "inventory":
        write_csv(a.out, inventory(a.root, a.negative, a.positive))
        return
    rows = audit(a.root, read_csv(a.manifest), a.allow_image_level)
    rows = assign(rows, a.folds, a.test_count, a.seed)
    candidates = list(review_pairs(a.root, rows))
    summary = {"counts": dict(Counter(r["split"] + "/" + r["label"] for r in rows)),
               "missing_patient_ids": sum(not r["patient_id"] for r in rows),
               "near_duplicate_candidates": candidates, "seed": a.seed, "folds": a.folds}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # The plan is written last. Review the audit before any training.
    a.out.with_suffix(".audit.json").write_text(json.dumps(summary, indent=2))
    write_csv(a.out, rows)
    print(json.dumps({k: v for k, v in summary.items() if k != "near_duplicate_candidates"}),
          "candidate_pairs", len(candidates))


if __name__ == "__main__":
    main()
