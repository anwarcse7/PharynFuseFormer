"""Cross-validation, final refit and held-out scoring with distinct entry points."""
import argparse
import importlib.metadata as metadata
import json
import math
import os
import platform
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import audit, digest, read_csv, validate_plan, write_csv
from images import ThroatImages
from models import MODELS, SETTINGS, VARIANTS, make_model
from reports import plot_report, summarize, validate_oof


def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_json(path, data):
    with Path(path).open("w") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def save_weights(net, folder):
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        torch.save(net.state_dict(), f)
    os.replace(f.name, folder/"weights.pt")


def env_record():
    return dict(python=platform.python_version(), torch=torch.__version__,
                torchvision=metadata.version("torchvision"), numpy=np.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)


def loader(root, rows, train, cfg):
    data = ThroatImages(root, rows, train=train, size=cfg["size"])
    return DataLoader(data, batch_size=cfg["batch_size"], shuffle=train, num_workers=0)


@torch.inference_mode()
def score(net, data, device, fold):
    net.eval()
    records = []
    for x, y, ids in data:
        logits = net(x.to(device)).flatten()
        probabilities = torch.sigmoid(logits).cpu().tolist()
        for key, target, p in zip(ids, y.tolist(), probabilities):
            records.append(dict(image_id=key, label=int(target), probability=float(p), fold=str(fold)))
    return records


def train_epoch(net, data, optimizer, scaler, device, clip):
    net.train()
    total = correct = n = 0
    for x, y, _ in data:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            z = net(x).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(z, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        scaler.scale(loss).backward()
        if clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        n += len(y)
        total += float(loss.detach())*len(y)
        correct += int(((z.detach() >= 0) == y.bool()).sum())
    return total/n, correct/n


def fraction(epoch, epochs):
    # epoch is zero-based. For shortened smoke runs, use only warmup.
    if epoch < 5:
        return (epoch+1)/5
    return .5*(1 + math.cos(math.pi*(epoch-4)/max(1, epochs-5)))


def fit(cfg, root, training, validation, folder, fold, device):
    seed_all(cfg["seed"])
    net = make_model(cfg["model"], cfg["variant"], cfg["depth"], cfg["pretrained"]).to(device)
    is_proposed = cfg["model"] == "pharyn"
    if cfg["optimizer"] == "adamw":
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=0.)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    tr = loader(root, training, True, cfg)
    va = loader(root, validation, False, cfg) if validation else None
    history, predictions = [], []
    for epoch in range(cfg["epochs"]):
        lr = cfg["lr"]*(fraction(epoch, cfg["epochs"]) if is_proposed else 1.)
        for group in opt.param_groups:
            group["lr"] = lr
        loss, acc = train_epoch(net, tr, opt, scaler, device, is_proposed)
        record = dict(epoch=epoch+1, lr=lr, train_loss=loss, train_accuracy=acc)
        if va is not None:
            predictions = score(net, va, device, fold)
            record["validation_accuracy"] = summarize(predictions)["accuracy"]
            probs = np.clip([r["probability"] for r in predictions], 1e-12, 1-1e-12)
            labels = np.array([r["label"] for r in predictions])
            record["validation_loss"] = float(-np.mean(labels*np.log(probs)+(1-labels)*np.log1p(-probs)))
        history.append(record)
        write_csv(folder/"history.csv", history)
    save_weights(net, folder)
    return predictions


def check_plan(root, path, allow_image_level):
    rows = read_csv(path)
    if not rows or any(not r.get("sha256") for r in rows):
        raise ValueError("Use a frozen plan with file hashes")
    rows = audit(root, rows, allow_image_level)
    folds = len({r["fold"] for r in rows if r["split"] == "dev"})
    validate_plan(rows, folds)
    return rows, folds


def run_fit(a):
    rows, folds = check_plan(a.root, a.plan, a.allow_image_level)
    if a.epochs < 1 or a.size < 28 or a.size % 28 or (a.batch_size is not None and a.batch_size < 1):
        raise ValueError("Invalid epochs, image size or batch size")
    if a.model != "pharyn" and (a.variant != "full" or a.depth != 2):
        raise ValueError("Choose a proposed-model ablation only with --model pharyn")
    if a.model == "pharyn" and a.pretrained:
        raise ValueError("No proposed-model pretrained weights supplied")
    opt, lr, batch = SETTINGS[a.model]
    cfg = dict(stage=a.stage, model=a.model, variant=a.variant, depth=a.depth, seed=a.seed,
               size=a.size, pretrained=a.pretrained, epochs=a.epochs, optimizer=opt, lr=lr,
               batch_size=a.batch_size or batch, weight_decay=.0001 if opt == "adamw" else 0.,
               threshold=.5, plan_sha256=digest(a.plan.read_bytes()), versions=env_record())
    if a.stage == "refit":
        validate_oof(a.cv_run, a.plan)
        prior = json.loads((a.cv_run/"config.json").read_text())
        for key in ("model", "variant", "depth", "seed", "size", "pretrained", "epochs", "batch_size"):
            if cfg[key] != prior[key]:
                raise ValueError(f"Refit differs from selected CV run at {key}")
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=False)
    save_json(a.out/"config.json", cfg)
    dev = [r for r in rows if r["split"] == "dev"]
    if a.stage == "refit":
        fit(cfg, a.root, dev, [], a.out, -1, device)
        return
    all_rows, fold_metrics = [], []
    for f in map(str, range(folds)):
        folder = a.out/f"fold-{f}"
        folder.mkdir()
        train = [r for r in dev if r["fold"] != f]
        val = [r for r in dev if r["fold"] == f]
        pred = fit(cfg, a.root, train, val, folder, f, device)
        write_csv(folder/"predictions.csv", pred)
        fold_metrics.append(summarize(pred))
        all_rows.extend(pred)
    write_csv(a.out/"predictions.csv", all_rows)
    validate_oof(a.out, a.plan)
    acc = [m["accuracy"] for m in fold_metrics]
    save_json(a.out/"metrics.json", dict(per_fold=fold_metrics, pooled_oof=summarize(all_rows),
              mean_fold_accuracy=float(np.mean(acc)), sample_sd_fold_accuracy=float(np.std(acc, ddof=1))))
    plot_report(all_rows, a.out)


def load_final(run, device):
    cfg = json.loads((run/"config.json").read_text())
    if cfg["stage"] != "refit":
        raise ValueError("A final development refit is required")
    net = make_model(cfg["model"], cfg["variant"], cfg["depth"]).to(device)
    net.load_state_dict(torch.load(run/"weights.pt", map_location=device, weights_only=True))
    return net.eval(), cfg


def run_test(a):
    device = torch.device(a.device)
    net, cfg = load_final(a.run, device)
    if cfg["plan_sha256"] != digest(a.plan.read_bytes()):
        raise ValueError("Held-out plan differs from the one used at refit")
    rows, _ = check_plan(a.root, a.plan, a.allow_image_level)
    test = [r for r in rows if r["split"] == "test"]
    folder = a.run/"heldout"
    folder.mkdir(exist_ok=False)
    pred = score(net, loader(a.root, test, False, cfg), device, -1)
    write_csv(folder/"predictions.csv", pred)
    save_json(folder/"metrics.json", summarize(pred))
    plot_report(pred, folder)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for stage in ("cv", "refit", "test"):
        p = sub.add_parser(stage)
        p.add_argument("--root", required=True, type=Path)
        p.add_argument("--plan", required=True, type=Path)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--allow-image-level", action="store_true")
        if stage == "test":
            p.add_argument("--run", required=True, type=Path)
            continue
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--model", choices=MODELS, default="pharyn")
        p.add_argument("--variant", choices=VARIANTS, default="full")
        p.add_argument("--depth", choices=[2, 3], type=int, default=2)
        p.add_argument("--pretrained", action="store_true")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--epochs", type=int, default=100)
        p.add_argument("--size", type=int, default=224)
        p.add_argument("--batch-size", type=int)
        if stage == "refit":
            p.add_argument("--cv-run", required=True, type=Path)
    args = cli.parse_args()
    (run_test if args.stage == "test" else run_fit)(args)


if __name__ == "__main__":
    main()
