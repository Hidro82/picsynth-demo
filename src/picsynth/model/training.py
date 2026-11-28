"""Training and validation of fixed-capacity layout-input variants."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from picsynth.model.input_modes import LAYOUT_INPUT_MODES

METRIC_FIELDS = [
    "epoch",
    "global_step",
    "g_total",
    "g_adversarial",
    "g_feature_matching",
    "g_low_frequency",
    "g_pixel",
    "g_perceptual",
    "d_total",
    "d_real_logit",
    "d_fake_logit",
    "d_margin",
    "val_l1",
    "val_low_frequency",
    "val_high_frequency",
    "val_real_logit",
    "val_fake_logit",
    "val_margin",
    "epoch_seconds",
    "steps_per_second",
    "gpu_peak_gib",
]


def adversarial_warmup_active(epoch: int, loss_mode: str, warmup_epochs: int) -> bool:
    return loss_mode in ("gan", "hybrid") and epoch <= warmup_epochs


def save_checkpoint_atomic(
    checkpoint: dict, path: Path, keep_previous: bool = False
) -> None:
    import torch

    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    if keep_previous and path.exists():
        previous = path.with_name("previous.pt")
        previous_tmp = previous.with_suffix(".pt.tmp")
        shutil.copy2(path, previous_tmp)
        os.replace(previous_tmp, previous)
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _approx_frame_bytes(manifest: dict) -> int:
    frame = next(iter(manifest["frames"].values()))
    pixels = int(frame["width"]) * int(frame["height"])
    return pixels * (len(manifest["channels"]["stored"]) + 3)


def set_seed(seed: int, deterministic: bool = True) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
        torch.backends.cudnn.allow_tf32 = not deterministic


def rng_state() -> dict[str, Any]:
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def set_requires_grad(module: Any, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def tensor_image(tensor: Any) -> Image.Image:
    array = tensor.detach().float().cpu().clamp(-1, 1)
    array = ((array + 1.0) * 127.5).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array, mode="RGB")


def layout_image(layout: Any) -> Image.Image:
    values = layout.detach().float().cpu()
    height, width = values.shape[-2:]
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    colors = {
        "facet_polished_prox": (0.1, 0.1, 0.35),
        "facet_diced_prox": (0.35, 0.1, 0.1),
        "facet_metal_damaged_prox": (0.35, 0.2, 0.0),
        "structure": (0.0, 0.8, 1.0),
        "structure_outline": (1.0, 0.85, 0.0),
        "grating": (1.0, 0.0, 0.8),
        "metal": (0.2, 1.0, 0.2),
        "text": (1.0, 0.15, 0.15),
        "lithography_marker": (0.6, 0.4, 1.0),
    }
    default_order = tuple(colors.keys())
    indices = list(range(min(len(colors), values.shape[0])))
    channel_names = getattr(layout_image, "channel_names", None)
    if channel_names:
        indexed = {name: idx for idx, name in enumerate(channel_names)}
        selected = [indexed[name] for name in default_order if name in indexed]
        if selected:
            indices = selected
    for index in indices:
        name = (
            channel_names[index]
            if channel_names and index < len(channel_names)
            else None
        )
        color = colors.get(name, (0.9, 0.9, 0.9))
        mask = values[index].numpy()[..., None]
        rgb = np.maximum(rgb, mask * np.asarray(color, dtype=np.float32))
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), mode="RGB")


def save_preview(
    path: Path,
    layout: Any,
    generated: Any,
    real: Any,
    stems: list[str],
    crop_xy: Any,
    channel_names: tuple[str, ...],
    scores: list[float] | None = None,
    limit: int | None = None,
) -> None:
    count = layout.shape[0] if limit is None else min(limit, layout.shape[0])
    size = int(layout.shape[-1])
    header = 24
    canvas = Image.new("RGB", (size * 3, (size + header) * count), "white")
    from PIL import ImageDraw

    draw = ImageDraw.Draw(canvas)
    layout_image.channel_names = channel_names
    for row in range(count):
        top = row * (size + header)
        xy = crop_xy[row].tolist()
        label = f"{stems[row]} @ {xy[0]},{xy[1]}"
        if scores is not None:
            label += f"  fill={scores[row]:.3f}"
        draw.text((4, top + 6), label, fill="black")
        images = (
            layout_image(layout[row]),
            tensor_image(generated[row]),
            tensor_image(real[row]),
        )
        for column, image in enumerate(images):
            canvas.paste(image, (column * size, top + header))
    layout_image.channel_names = None
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


def autocast_context(device: Any, enabled: bool) -> Any:
    import torch

    if device.type != "cuda":
        return nullcontext()
    return torch.amp.autocast("cuda", enabled=enabled)


def style_inputs(
    batch: dict[str, Any], device: Any, appearance_dim: int, randomize: bool
) -> tuple[Any, ...]:
    import torch

    batch_size = batch["layout"].shape[0]
    appearance = (
        torch.randn(batch_size, appearance_dim, device=device)
        if randomize
        else torch.zeros(batch_size, appearance_dim, device=device)
    )
    return (
        batch["camera_id"].to(device, non_blocking=True),
        batch["illumination_id"].to(device, non_blocking=True),
        batch["color_id"].to(device, non_blocking=True),
        batch["numeric"].to(device, non_blocking=True),
        batch["numeric_valid"].to(device, non_blocking=True),
        appearance,
    )


PREVIEW_SCORE_CHANNELS = (
    "structure",
    "structure_outline",
    "grating",
    "metal",
    "text",
    "lithography_marker",
)
PREVIEW_FACET_CHANNELS = (
    "facet_polished_prox",
    "facet_diced_prox",
    "facet_metal_damaged_prox",
)


def validate(
    generator: Any,
    discriminator: Any,
    loader: Any,
    device: Any,
    amp_enabled: bool,
    appearance_dim: int,
    blur_kernel: int,
    max_batches: int,
    loss_mode: str = "gan",
    channel_names: tuple[str, ...] = (),
    preview_rows: int = 6,
) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F
    from picsynth.model.losses import (
        discriminator_logits,
        high_frequency_l1,
        low_frequency_l1,
    )

    generator.eval()
    if discriminator is not None:
        discriminator.eval()
    totals = {
        "l1": 0.0,
        "low_frequency": 0.0,
        "high_frequency": 0.0,
        "real_logit": 0.0,
        "fake_logit": 0.0,
    }
    batches = 0
    score_indices = [
        channel_names.index(name)
        for name in PREVIEW_SCORE_CHANNELS
        if name in channel_names
    ]
    facet_indices = [
        channel_names.index(name)
        for name in PREVIEW_FACET_CHANNELS
        if name in channel_names
    ]
    candidates: dict[str, tuple[float, dict[str, Any]]] = {}
    facet_candidates: dict[str, tuple[float, dict[str, Any]]] = {}
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break
            layout = batch["layout"].to(device, non_blocking=True)
            real = batch["real"].to(device, non_blocking=True)
            if device.type == "cuda":
                layout = layout.contiguous(memory_format=torch.channels_last)
                real = real.contiguous(memory_format=torch.channels_last)
            style = style_inputs(batch, device, appearance_dim, randomize=False)
            with autocast_context(device, amp_enabled):
                generated = generator(layout, *style)
                totals["l1"] += F.l1_loss(generated, real).item()
                totals["low_frequency"] += low_frequency_l1(
                    generated, real, blur_kernel
                ).item()
                totals["high_frequency"] += high_frequency_l1(
                    generated, real, blur_kernel
                ).item()
                if loss_mode in ("gan", "hybrid") and discriminator is not None:
                    real_outputs = discriminator(real)
                    fake_outputs = discriminator(generated)
                    totals["real_logit"] += discriminator_logits(real_outputs).item()
                    totals["fake_logit"] += discriminator_logits(fake_outputs).item()
            batches += 1
            if score_indices:
                scores = layout[:, score_indices].float().amax(dim=1).mean(dim=(1, 2))
            else:
                scores = layout.float().mean(dim=(1, 2, 3))
            facet_scores = (
                layout[:, facet_indices].float().amax(dim=1).mean(dim=(1, 2))
                if facet_indices
                else None
            )
            for row, stem in enumerate(batch["stem"]):
                score = float(scores[row])
                entry = {
                    "layout": layout[row].detach().float().cpu(),
                    "generated": generated[row].detach().float().cpu(),
                    "real": real[row].detach().float().cpu(),
                    "stem": stem,
                    "crop_xy": batch["crop_xy"][row].cpu(),
                    "score": score,
                }
                previous = candidates.get(stem)
                if previous is None or previous[0] < score:
                    candidates[stem] = (score, entry)
                if facet_scores is not None:
                    facet_score = float(facet_scores[row])
                    if facet_score > 0.0:
                        seen = facet_candidates.get(stem)
                        if seen is None or seen[0] < facet_score:
                            facet_candidates[stem] = (
                                facet_score,
                                {**entry, "score": facet_score},
                            )
            if len(candidates) > preview_rows * 4:
                keep = sorted(candidates.items(), key=lambda item: -item[1][0])
                candidates = dict(keep[: preview_rows * 2])
            if len(facet_candidates) > preview_rows * 4:
                keep = sorted(facet_candidates.items(), key=lambda item: -item[1][0])
                facet_candidates = dict(keep[: preview_rows * 2])
    generator.train()
    if discriminator is not None:
        discriminator.train()
    if not batches or not candidates:
        raise ValueError("Validation loader produced no batches")
    facet_rows = min(len(facet_candidates), preview_rows // 2)
    chosen = [
        entry
        for _, entry in sorted(facet_candidates.values(), key=lambda item: -item[0])[
            :facet_rows
        ]
    ]
    chosen_stems = {entry["stem"] for entry in chosen}
    for _, entry in sorted(candidates.values(), key=lambda item: -item[0]):
        if len(chosen) >= preview_rows:
            break
        if entry["stem"] in chosen_stems:
            continue
        chosen.append(entry)
        chosen_stems.add(entry["stem"])
    preview = {
        "layout": torch.stack([entry["layout"] for entry in chosen]),
        "generated": torch.stack([entry["generated"] for entry in chosen]),
        "real": torch.stack([entry["real"] for entry in chosen]),
        "stems": [entry["stem"] for entry in chosen],
        "crop_xy": torch.stack([entry["crop_xy"] for entry in chosen]),
        "scores": [entry["score"] for entry in chosen],
    }
    averages = {name: value / batches for name, value in totals.items()}
    averages["margin"] = averages["real_logit"] - averages["fake_logit"]
    averages["_preview"] = preview
    return averages


def train(args: argparse.Namespace) -> None:
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from picsynth.model.dataset import FrameGroupedBatchSampler, LayoutCropDataset
    from picsynth.model.architecture import (
        generator_from_config,
        validate_generator_transfer,
        MultiScalePhotoDiscriminator,
        StyleConfig,
        initialize_renderer_weights,
    )
    from picsynth.model.losses import (
        discriminator_hinge_loss,
        discriminator_logits,
        feature_matching_loss,
        generator_hinge_loss,
        low_frequency_l1,
    )

    loss_mode: str = args.loss_mode
    set_seed(args.seed, args.deterministic)
    device = torch.device(
        args.device
        if args.device != "auto"
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    if device.type == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    amp_enabled = bool(args.amp and device.type == "cuda")
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    channel_names = tuple(manifest["channels"]["order"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_bytes = int(args.frame_cache_gb * 1000000000.0) // max(1, args.workers)
    train_dataset = LayoutCropDataset(
        manifest_path,
        "train",
        crop_size=args.crop_size,
        patches_per_frame=args.patches_per_frame,
        deterministic=False,
        seed=args.seed,
        foreground_probability=args.foreground_probability,
        facet_probability=args.facet_probability,
        cache_bytes=cache_bytes,
    )
    validation_dataset = LayoutCropDataset(
        manifest_path,
        "validation",
        crop_size=args.crop_size,
        patches_per_frame=args.validation_crops_per_frame,
        deterministic=True,
        seed=args.validation_seed if args.validation_seed is not None else args.seed,
        foreground_probability=1.0,
        facet_probability=args.facet_probability,
        cache_bytes=cache_bytes,
    )
    loader_kwargs = {
        "batch_size": args.batch,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    if args.frames_per_batch > 0:
        frames_per_batch = min(
            args.batch,
            max(args.frames_per_batch, -(-args.batch // args.patches_per_frame)),
        )
        train_sampler = FrameGroupedBatchSampler(
            len(train_dataset.stems),
            args.patches_per_frame,
            args.batch,
            frames_per_batch,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0,
        )
        frame_gb = _approx_frame_bytes(manifest) / 1000000000.0
        print(
            f"sampler: {frames_per_batch} frames per batch of {args.batch} ({frames_per_batch / args.batch:.2f} decodes/crop, {frames_per_batch * frame_gb:.1f} GB live per worker) vs {cache_bytes / 1000000000.0:.1f} GB cache per worker"
        )
    else:
        train_loader = DataLoader(
            train_dataset, shuffle=True, drop_last=True, **loader_kwargs
        )
    validation_loader = DataLoader(
        validation_dataset, shuffle=False, drop_last=False, **loader_kwargs
    )
    style_meta = manifest.get("style", {}) if isinstance(manifest, dict) else {}
    camera_names = style_meta.get("camera_names") or ["default"]
    illumination_names = style_meta.get("illumination_names") or ["default"]
    color_names = style_meta.get("color_names") or ["default"]
    numeric_features = style_meta.get("numeric_features") or ["f0", "f1", "f2"]
    style_config = StyleConfig(
        camera_count=max(1, len(camera_names)),
        illumination_count=max(1, len(illumination_names)),
        color_count=max(1, len(color_names)),
        numeric_features=max(1, len(numeric_features)),
        appearance_dim=args.appearance_dim,
    )
    model_config = {
        "layout_channels": len(channel_names),
        "base_channels": args.base_channels,
        "style_config": asdict(style_config),
        "layout_resample_mode": args.layout_resample_mode,
        "condition_spade_on_style": args.condition_spade_on_style,
    }
    discriminator_config = {
        "base_channels": args.discriminator_channels,
        "scales": args.discriminator_scales,
        "layers": args.discriminator_layers,
    }
    if args.layout_input_mode != "full" or args.spade_layout_mode != "input":
        model_config.update(
            layout_input_mode=args.layout_input_mode,
            layout_channel_names=list(channel_names),
        )
    if args.spade_layout_mode != "input":
        model_config["spade_layout_mode"] = args.spade_layout_mode
    generator = generator_from_config(model_config).to(device)
    discriminator = (
        MultiScalePhotoDiscriminator(**discriminator_config).to(device)
        if loss_mode in ("gan", "hybrid")
        else None
    )
    if device.type == "cuda":
        generator.to(memory_format=torch.channels_last)
        if discriminator is not None:
            discriminator.to(memory_format=torch.channels_last)
    generator.apply(initialize_renderer_weights)
    if discriminator is not None:
        discriminator.apply(initialize_renderer_weights)
    optimizer_g = torch.optim.AdamW(
        generator.parameters(), lr=args.lr_g, betas=(0.0, 0.99)
    )
    optimizer_d = (
        torch.optim.AdamW(discriminator.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
        if discriminator is not None
        else None
    )
    scaler_g = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    scaler_d = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1
    global_step = 0
    best_validation = float("inf")
    manifest_hash = file_sha256(manifest_path)
    if args.resume and args.init_generator:
        raise ValueError("--resume and --init-generator are mutually exclusive")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("conditioning_policy", "nominal") != train_dataset.conditioning_policy:
            raise ValueError("Resume conditioning policy differs; use a new run or an explicit nominal manifest")
        expected = {
            "model_config": model_config,
            "channel_names": channel_names,
            "manifest_sha256": manifest_hash,
            "conditioning_policy": train_dataset.conditioning_policy,
        }
        if loss_mode in ("gan", "hybrid"):
            expected["discriminator_config"] = discriminator_config
        for key, value in expected.items():
            saved = checkpoint.get(key, "nominal") if key == "conditioning_policy" else checkpoint[key]
            if key == "channel_names":
                saved = tuple(saved)
            if saved != value:
                raise ValueError(f"Resume {key} differs: {saved} != {value}")
        for key, value in (
            ("loss_mode", loss_mode),
            ("adversarial_warmup_epochs", args.adversarial_warmup_epochs),
        ):
            if key in checkpoint and checkpoint[key] != value:
                raise ValueError(f"Resume {key} differs: {checkpoint[key]} != {value}")
        generator.load_state_dict(checkpoint["generator"])
        if discriminator is not None and "discriminator" in checkpoint:
            discriminator.load_state_dict(checkpoint["discriminator"])
        optimizer_g.load_state_dict(checkpoint["optimizer_g"])
        if optimizer_d is not None and "optimizer_d" in checkpoint:
            optimizer_d.load_state_dict(checkpoint["optimizer_d"])
        scaler_g.load_state_dict(checkpoint["scaler_g"])
        if "scaler_d" in checkpoint:
            scaler_d.load_state_dict(checkpoint["scaler_d"])
        for group in optimizer_g.param_groups:
            group["lr"] = args.lr_g
        if optimizer_d is not None:
            for group in optimizer_d.param_groups:
                group["lr"] = args.lr_d
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_validation = float(checkpoint["best_validation"])
        if args.frames_per_batch > 0:
            train_sampler.restore_after_epoch(
                int(checkpoint["epoch"]), checkpoint.get("train_sampler_state")
            )
        next_phase = (
            "warmup"
            if adversarial_warmup_active(
                start_epoch, loss_mode, args.adversarial_warmup_epochs
            )
            else loss_mode
        )
        print(
            f"Resuming {Path(args.resume).resolve()} | completed epoch {checkpoint['epoch']} | next epoch {start_epoch}, global_step={global_step}, phase={next_phase}"
        )
    elif args.init_generator:
        checkpoint = torch.load(
            args.init_generator, map_location="cpu", weights_only=False
        )
        source_config = checkpoint["model_config"]
        validate_generator_transfer(source_config, model_config)
        if tuple(checkpoint["channel_names"]) != channel_names:
            raise ValueError("--init-generator channel order differs")
        if (
            args.layout_input_mode != "full"
            and checkpoint["manifest_sha256"] != manifest_hash
        ):
            raise ValueError("--init-generator dataset manifest differs")
        generator.load_state_dict(checkpoint["generator"])
        print(
            f"Initialized generator from epoch {checkpoint.get('epoch')} step {checkpoint.get('global_step')}: {args.init_generator}"
        )
    provenance = {
        "schema": "picsynth.layout_renderer_training.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest_hash,
            "conditioning_policy": train_dataset.conditioning_policy,
        "channel_names": list(channel_names),
        "detector_holdout_excluded": manifest.get("splits", {}).get(
            "detector_holdout_excluded", []
        ),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "model": model_config,
        "discriminator": discriminator_config,
        "training": vars(args),
        "train_frames": len(train_dataset.stems),
        "validation_frames": len(validation_dataset.stems),
    }
    if args.resume:
        old_config_path = out_dir / "train_config.json"
        old_training = (
            json.loads(old_config_path.read_text(encoding="utf-8"))["training"]
            if old_config_path.is_file()
            else {}
        )
        resume_record = {
            "created_at_utc": provenance["created_at_utc"],
            "checkpoint": str(Path(args.resume).resolve()),
            "completed_epoch": start_epoch - 1,
            "global_step": global_step,
            "previous_batch": old_training.get("batch"),
            "batch": args.batch,
            "batches_per_epoch": len(train_loader),
        }
        provenance["resume_from"] = resume_record
        with (out_dir / "resume_history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(resume_record, ensure_ascii=False) + "\n")
    (out_dir / "train_config.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics_path = out_dir / "metrics.csv"
    if not metrics_path.exists():
        with metrics_path.open("w", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=METRIC_FIELDS).writeheader()
    perceptual_loss_fn = None
    if loss_mode in ("perceptual", "hybrid"):
        from picsynth.model.losses import VGGPerceptual

        perceptual_loss_fn = VGGPerceptual().to(device)
    if args.epochs < start_epoch:
        raise ValueError(f"--epochs is the final epoch and must be >= {start_epoch}")
    if args.resume:
        restore_rng_state(checkpoint["rng_state"])
    else:
        set_seed(args.seed, args.deterministic)
    stop = False
    for epoch in range(start_epoch, args.epochs + 1):
        in_warmup = adversarial_warmup_active(
            epoch, loss_mode, args.adversarial_warmup_epochs
        )
        epoch_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        totals = {
            name: 0.0
            for name in (
                "g_total",
                "g_adversarial",
                "g_feature_matching",
                "g_low_frequency",
                "g_pixel",
                "g_perceptual",
                "d_total",
                "d_real_logit",
                "d_fake_logit",
            )
        }
        batches = 0
        for batch in train_loader:
            layout = batch["layout"].to(device, non_blocking=True)
            real = batch["real"].to(device, non_blocking=True)
            if device.type == "cuda":
                layout = layout.contiguous(memory_format=torch.channels_last)
                real = real.contiguous(memory_format=torch.channels_last)
            style = style_inputs(batch, device, args.appearance_dim, randomize=True)
            real_logit = 0.0
            fake_logit = 0.0
            loss_d_val = 0.0
            if (
                loss_mode in ("gan", "hybrid")
                and (not in_warmup)
                and (discriminator is not None)
            ):
                assert optimizer_d is not None
                set_requires_grad(discriminator, True)
                optimizer_d.zero_grad(set_to_none=True)
                with torch.no_grad():
                    with autocast_context(device, amp_enabled):
                        generated_d = generator(layout, *style)
                if args.r1_gamma > 0.0:
                    real_r1 = real.detach().requires_grad_(True)
                    real_outputs_r1 = discriminator(real_r1)
                    r1_logits = discriminator_logits(real_outputs_r1)
                    r1_grad = torch.autograd.grad(
                        r1_logits.sum(), real_r1, create_graph=True
                    )[0]
                    r1_penalty = (
                        args.r1_gamma / 2 * r1_grad.pow(2).flatten(1).sum(1).mean()
                    )
                    with autocast_context(device, amp_enabled):
                        fake_outputs_d = discriminator(generated_d.detach())
                        loss_d = (
                            discriminator_hinge_loss(real_outputs_r1, fake_outputs_d)
                            + r1_penalty
                        )
                else:
                    with autocast_context(device, amp_enabled):
                        real_outputs_r1 = discriminator(real)
                        fake_outputs_d = discriminator(generated_d.detach())
                        loss_d = discriminator_hinge_loss(
                            real_outputs_r1, fake_outputs_d
                        )
                scaler_d.scale(loss_d).backward()
                scaler_d.step(optimizer_d)
                scaler_d.update()
                loss_d_val = loss_d.item()
                real_logit = discriminator_logits(real_outputs_r1).item()
            if discriminator is not None:
                set_requires_grad(discriminator, False)
            optimizer_g.zero_grad(set_to_none=True)
            adversarial_val = feature_matching_val = 0.0
            pixel_val = perceptual_val = 0.0
            with autocast_context(device, amp_enabled):
                generated = generator(layout, *style)
                low_frequency = low_frequency_l1(generated, real, args.blur_kernel)
                if loss_mode == "perceptual" and perceptual_loss_fn is not None:
                    pixel_loss = F.l1_loss(generated, real)
                    perceptual_loss = perceptual_loss_fn(generated, real)
                    loss_g = (
                        args.lambda_pixel * pixel_loss
                        + args.lambda_low_frequency * low_frequency
                        + args.lambda_perceptual * perceptual_loss
                    )
                    pixel_val = pixel_loss.item()
                    perceptual_val = perceptual_loss.item()
                elif in_warmup:
                    pixel_loss = F.l1_loss(generated, real)
                    loss_g = (
                        args.lambda_pixel * pixel_loss
                        + args.lambda_low_frequency * low_frequency
                    )
                    pixel_val = pixel_loss.item()
                elif loss_mode == "hybrid" and perceptual_loss_fn is not None:
                    assert discriminator is not None
                    fake_outputs = discriminator(generated)
                    adversarial = generator_hinge_loss(fake_outputs)
                    pixel_loss = F.l1_loss(generated, real)
                    perceptual_loss = perceptual_loss_fn(generated, real)
                    loss_g = (
                        args.lambda_adversarial * adversarial
                        + args.lambda_pixel * pixel_loss
                        + args.lambda_low_frequency * low_frequency
                        + args.lambda_perceptual * perceptual_loss
                    )
                    adversarial_val = adversarial.item()
                    fake_logit = discriminator_logits(fake_outputs).item()
                    pixel_val = pixel_loss.item()
                    perceptual_val = perceptual_loss.item()
                else:
                    assert discriminator is not None
                    real_outputs = discriminator(real)
                    fake_outputs = discriminator(generated)
                    adversarial = generator_hinge_loss(fake_outputs)
                    feature_matching = feature_matching_loss(real_outputs, fake_outputs)
                    pixel_loss = F.l1_loss(generated, real)
                    loss_g = (
                        args.lambda_adversarial * adversarial
                        + args.lambda_feature_matching * feature_matching
                        + args.lambda_low_frequency * low_frequency
                        + args.lambda_pixel * pixel_loss
                    )
                    adversarial_val = adversarial.item()
                    feature_matching_val = feature_matching.item()
                    fake_logit = discriminator_logits(fake_outputs).item()
                    pixel_val = pixel_loss.item()
            scaler_g.scale(loss_g).backward()
            scaler_g.step(optimizer_g)
            scaler_g.update()
            values = {
                "g_total": loss_g.item(),
                "g_adversarial": adversarial_val,
                "g_feature_matching": feature_matching_val,
                "g_low_frequency": low_frequency.item(),
                "g_pixel": pixel_val,
                "g_perceptual": perceptual_val,
                "d_total": loss_d_val,
                "d_real_logit": real_logit,
                "d_fake_logit": fake_logit,
            }
            for name, value in values.items():
                totals[name] += value
            batches += 1
            global_step += 1
            if global_step == 1 or global_step % args.log_every == 0:
                margin = real_logit - fake_logit
                mode_tag = "warmup" if in_warmup else loss_mode
                print(
                    f"[epoch {epoch} step {global_step} {mode_tag}] G={values['g_total']:.4f} D={values['d_total']:.4f} FM={values['g_feature_matching']:.4f} low={values['g_low_frequency']:.4f} pixel={values['g_pixel']:.4f} margin={margin:.4f}"
                )
            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break
        if not batches:
            raise ValueError("Training loader produced no full batch")
        validation = validate(
            generator,
            discriminator,
            validation_loader,
            device,
            amp_enabled,
            args.appearance_dim,
            args.blur_kernel,
            args.validation_batches,
            loss_mode=loss_mode,
            channel_names=channel_names,
            preview_rows=args.preview_rows,
        )
        preview = validation.pop("_preview")
        preview["layout"] = generator.layout_input(preview["layout"])
        save_preview(
            out_dir / "previews" / f"epoch_{epoch:04d}.jpg",
            **preview,
            channel_names=generator.layout_input.preview_channel_names or channel_names,
        )
        averages = {name: value / batches for name, value in totals.items()}
        epoch_seconds = time.perf_counter() - epoch_started
        gpu_peak_gib = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        row = {
            "epoch": epoch,
            "global_step": global_step,
            **averages,
            "d_margin": averages["d_real_logit"] - averages["d_fake_logit"],
            "val_l1": validation["l1"],
            "val_low_frequency": validation["low_frequency"],
            "val_high_frequency": validation["high_frequency"],
            "val_real_logit": validation["real_logit"],
            "val_fake_logit": validation["fake_logit"],
            "val_margin": validation["margin"],
            "epoch_seconds": epoch_seconds,
            "steps_per_second": batches / max(epoch_seconds, 1e-09),
            "gpu_peak_gib": gpu_peak_gib,
        }
        for field in METRIC_FIELDS:
            row.setdefault(field, 0.0)
        with metrics_path.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=METRIC_FIELDS).writerow(row)
        score = validation["low_frequency"]
        best_validation = min(best_validation, score)
        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "model_config": model_config,
            "discriminator_config": discriminator_config,
            "channel_names": list(channel_names),
            "manifest_sha256": manifest_hash,
            "conditioning_policy": train_dataset.conditioning_policy,
            "style_names": {
                "camera": list(camera_names),
                "illumination": list(illumination_names),
                "color": list(color_names),
            },
            "generator": generator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "scaler_g": scaler_g.state_dict(),
            "validation": validation,
            "best_validation": best_validation,
            "rng_state": rng_state(),
            "train_sampler_state": train_sampler.state_dict()
            if args.frames_per_batch > 0
            else None,
            "loss_mode": loss_mode,
            "adversarial_warmup_epochs": args.adversarial_warmup_epochs,
        }
        if discriminator is not None:
            checkpoint["discriminator"] = discriminator.state_dict()
        if optimizer_d is not None:
            checkpoint["optimizer_d"] = optimizer_d.state_dict()
            checkpoint["scaler_d"] = scaler_d.state_dict()
        checkpoints = out_dir / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        if score <= best_validation:
            save_checkpoint_atomic(checkpoint, checkpoints / "best.pt")
        save_checkpoint_atomic(
            checkpoint, checkpoints / "latest.pt", keep_previous=True
        )
        print(
            f"[epoch {epoch}] val_low={validation['low_frequency']:.4f} val_high={validation['high_frequency']:.4f} val_L1={validation['l1']:.4f} margin={validation['margin']:.4f} best={best_validation:.4f} time={epoch_seconds:.1f}s peak={gpu_peak_gib:.2f}GiB"
        )
        if stop:
            break


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the layout-conditioned Full or Semantic generator."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-seed",
        type=int,
        default=None,
        help="Fixed validation crop seed; default follows training seed for legacy runs",
    )
    parser.add_argument("--crop-size", type=int, choices=(256, 512), default=256)
    parser.add_argument("--patches-per-frame", type=int, default=8)
    parser.add_argument("--validation-crops-per-frame", type=int, default=2)
    parser.add_argument(
        "--frame-cache-gb",
        type=float,
        default=32.0,
        help="Total RAM budget for decoded frames, split evenly across workers. Decoding a frame costs ~120 ms and each is reused by --patches-per-frame crops, so caching is what makes that cost amortize.",
    )
    parser.add_argument(
        "--frames-per-batch",
        type=int,
        default=4,
        help="Draw each batch from this many frames instead of --batch unrelated ones; 0 restores global shuffling. Fewer frames per batch means fewer decodes per crop but less variety within a batch.",
    )
    parser.add_argument("--foreground-probability", type=float, default=0.75)
    parser.add_argument(
        "--facet-probability",
        type=float,
        default=0.0,
        help="Chance a crop is centred on a real die-edge facet instead of on structure density. The die/facet channels are otherwise starved: measured 1.2%% of training crops carrying any facet_polished_prox signal and 0%% carrying facet_metal_damaged_prox, because the structure-density picker actively selects against the mostly-empty die edge. Frames with no chip boundary are unaffected (they fall through to the normal picker).",
    )
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument(
        "--spade-layout-mode",
        choices=("input", "union"),
        default="input",
        help="Use the input masks or class-agnostic coverage union for SPADE; style unchanged",
    )
    parser.add_argument(
        "--layout-input-mode",
        choices=LAYOUT_INPUT_MODES,
        default="full",
        help="Input information ablation; inactive channels are zeroed in training and inference.",
    )
    parser.add_argument(
        "--layout-resample-mode",
        choices=("nearest", "area"),
        default="area",
        help="How the layout tensor is downsampled for the generator input and inside SPADE normalization. 'area' (default) averages instead of subsampling, so thin/high-frequency geometry (grating teeth, marker crosses, thin facet lines) survives; 'nearest' reproduces the original behaviour for A/B comparison.",
    )
    parser.add_argument(
        "--condition-spade-on-style",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed the (broadcast) style vector into SPADE's spatial conv alongside the layout, so gamma/beta depend on style and position jointly. Disable to reproduce the original style-is-uniform-per-image behaviour for A/B comparison.",
    )
    parser.add_argument("--appearance-dim", type=int, default=8)
    parser.add_argument("--discriminator-channels", type=int, default=32)
    parser.add_argument("--discriminator-scales", type=int, default=3)
    parser.add_argument("--discriminator-layers", type=int, default=4)
    parser.add_argument("--lr-g", type=float, default=0.0002)
    parser.add_argument("--lr-d", type=float, default=0.0002)
    parser.add_argument("--lambda-adversarial", type=float, default=1.0)
    parser.add_argument("--lambda-feature-matching", type=float, default=10.0)
    parser.add_argument("--lambda-low-frequency", type=float, default=5.0)
    parser.add_argument("--blur-kernel", type=int, default=17)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=6,
        help="Rows in each epoch preview. Rows are the highest-occupancy crop of each of the top-scoring validation frames, so the same crops recur every epoch and across runs, and empty background crops are never shown.",
    )
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--init-generator")
    parser.add_argument(
        "--loss-mode", choices=("gan", "perceptual", "hybrid"), default="gan"
    )
    parser.add_argument("--lambda-pixel", type=float, default=0.0)
    parser.add_argument("--lambda-perceptual", type=float, default=1.0)
    parser.add_argument("--adversarial-warmup-epochs", type=int, default=0)
    parser.add_argument("--r1-gamma", type=float, default=0.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
