"""Training loop for the style-conditioned pix2pix comparison."""

from __future__ import annotations
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from picsynth.model.dataset import LayoutCropDataset, FrameGroupedBatchSampler
from picsynth.model.architecture import StyleConfig
from picsynth.baseline.architecture import (
    Pix2PixGenerator,
    ConditionalPatchGAN,
    initialize,
)
from picsynth.data.io import sha256, write_json
from picsynth.model.training import (
    set_seed,
    rng_state,
    restore_rng_state,
    save_checkpoint_atomic,
    style_inputs,
    save_preview,
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--base", type=int, default=64)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    style = manifest["style"]
    names = manifest["channels"]["order"]
    style_config = asdict(
        StyleConfig(
            camera_count=len(style["camera_names"]),
            illumination_count=len(style["illumination_names"]),
            color_count=len(style["color_names"]),
            numeric_features=len(style["numeric_features"]),
        )
    )
    config = {
        k: v
        for k, v in vars(a).items()
        if k not in ("resume", "workers", "device", "out")
    }
    config.update(
        schema="picsynth.pix2pix_style_baseline.v1",
        manifest_sha256=sha256(a.manifest),
        conditioning_policy=manifest.get("conditioning_policy", "opaque_metal"),
        style_config=style_config,
        channel_names=names,
        lambda_l1=100,
        lr=0.0002,
        betas=[0.5, 0.999],
        crop_size=256,
        validation_seed=42,
        patches_per_frame=4,
        foreground_probability=0.75,
        facet_probability=0.1,
        lr_schedule="constant first half, linear decay second half",
        inference="eval, zero appearance, dropout off",
    )
    cp = out / "latest.pt"
    old = (
        json.loads((out / "train_config.json").read_text())
        if (out / "train_config.json").exists()
        else None
    )
    if old is not None and old != config:
        raise ValueError("Existing pix2pix recipe differs")
    if cp.exists() and (not a.resume):
        raise ValueError("Existing run: use --resume")
    if old is None and any(out.iterdir()):
        raise ValueError("Nonempty run without config")
    write_json(out / "train_config.json", config)
    set_seed(a.seed)
    torch.set_num_threads(4)
    device = torch.device(a.device)
    generator = Pix2PixGenerator(names, style_config, a.base).to(device)
    generator.apply(initialize)
    discriminator = ConditionalPatchGAN(base=a.base).to(device)
    discriminator.apply(initialize)
    optg = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optd = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    sg = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    sd = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train = LayoutCropDataset(
        a.manifest,
        "train",
        crop_size=256,
        patches_per_frame=4,
        seed=a.seed,
        foreground_probability=0.75,
        facet_probability=0.1,
        cache_bytes=2 * 1024**3,
    )
    val = LayoutCropDataset(
        a.manifest,
        "validation",
        crop_size=256,
        patches_per_frame=2,
        seed=42,
        deterministic=True,
        foreground_probability=0.75,
        facet_probability=0.1,
        cache_bytes=0,
    )
    sampler = FrameGroupedBatchSampler(
        len(train.stems), 4, a.batch, max(1, a.batch // 4), seed=a.seed
    )
    start = 1
    best = float("inf")
    history = []
    if cp.exists():
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        if ck["config"] != config:
            raise ValueError("Checkpoint recipe differs")
        generator.load_state_dict(ck["generator"])
        discriminator.load_state_dict(ck["discriminator"])
        optg.load_state_dict(ck["optg"])
        optd.load_state_dict(ck["optd"])
        sg.load_state_dict(ck["sg"])
        sd.load_state_dict(ck["sd"])
        start = ck["epoch"] + 1
        best = ck["best"]
        history = ck["history"]
        sampler.restore_after_epoch(ck["epoch"], ck["sampler"])
        restore_rng_state(ck["rng"])
    if start > a.epochs:
        print("Already complete", out, flush=True)
        return
    val_loader = DataLoader(
        val, batch_size=a.batch, num_workers=a.workers, shuffle=False
    )
    bce = nn.BCEWithLogitsLoss()
    for epoch in range(start, a.epochs + 1):
        factor = min(1.0, (a.epochs - epoch + 1) / max(1, a.epochs // 2))
        for opt in (optg, optd):
            for group in opt.param_groups:
                group["lr"] = 0.0002 * factor
        loader = DataLoader(
            train,
            batch_sampler=sampler,
            num_workers=a.workers,
            generator=torch.Generator().manual_seed(a.seed * 10000 + epoch),
        )
        generator.train()
        discriminator.train()
        totals = [0.0, 0.0]
        seen = 0
        for step, b in enumerate(loader, 1):
            layout = b["layout"].to(device)
            real = b["real"].to(device)
            st = style_inputs(b, device, 8, randomize=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                fake = generator(layout, *st)
                condition = generator.conditioning(layout, *st).detach()
                pred_real = discriminator(condition, real)
                pred_fake = discriminator(condition, fake.detach())
                dloss = 0.5 * (
                    bce(pred_real, torch.ones_like(pred_real))
                    + bce(pred_fake, torch.zeros_like(pred_fake))
                )
            if not torch.isfinite(dloss):
                raise FloatingPointError("Nonfinite D loss")
            optd.zero_grad(set_to_none=True)
            sd.scale(dloss).backward()
            sd.step(optd)
            sd.update()
            for param in discriminator.parameters():
                param.requires_grad_(False)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = discriminator(condition, fake)
                gloss = bce(pred, torch.ones_like(pred)) + 100 * F.l1_loss(fake, real)
            if not torch.isfinite(gloss):
                raise FloatingPointError("Nonfinite G loss")
            optg.zero_grad(set_to_none=True)
            sg.scale(gloss).backward()
            sg.step(optg)
            sg.update()
            for param in discriminator.parameters():
                param.requires_grad_(True)
            totals[0] += float(gloss.detach())
            totals[1] += float(dloss.detach())
            seen += 1
            if step % 50 == 0:
                print(
                    f"epoch={epoch} step={step}/{len(loader)} G={totals[0] / seen:.4f} D={totals[1] / seen:.4f}",
                    flush=True,
                )
        generator.eval()
        vloss = 0.0
        n = 0
        with torch.inference_mode():
            for b in val_loader:
                if n >= 800:
                    break
                layout = b["layout"].to(device)
                real = b["real"].to(device)
                with torch.autocast(
                    device_type=device.type, enabled=device.type == "cuda"
                ):
                    fake = generator(
                        layout, *style_inputs(b, device, 8, randomize=False)
                    )
                vloss += float(F.l1_loss(fake.float(), real)) * len(real)
                n += len(real)
                if n == len(real):
                    save_preview(
                        out / "preview_latest.jpg",
                        layout,
                        fake,
                        real,
                        b["stem"],
                        b["crop_xy"],
                        tuple(names),
                        limit=6,
                    )
        row = {
            "epoch": epoch,
            "g_loss": totals[0] / seen,
            "d_loss": totals[1] / seen,
            "val_l1": vloss / n,
        }
        improved = row["val_l1"] < best
        best = min(best, row["val_l1"])
        history.append(row)
        ck = {
            "config": config,
            "epoch": epoch,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optg": optg.state_dict(),
            "optd": optd.state_dict(),
            "sg": sg.state_dict(),
            "sd": sd.state_dict(),
            "rng": rng_state(),
            "sampler": sampler.state_dict(),
            "best": best,
            "history": history,
        }
        save_checkpoint_atomic(ck, cp, keep_previous=True)
        if improved:
            save_checkpoint_atomic(ck, out / "best.pt")
        with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        print(json.dumps(row), flush=True)
    write_json(out / "complete.json", {"epochs": a.epochs, "best_val_l1": best})


if __name__ == "__main__":
    main()
