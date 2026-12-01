"""Training for constrained cloud GPUs, with separate selection/calibration data.

No GPU is required to import or inspect this module. Training is initiated only
by an explicit call to finetune_multitask.
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from .agent import LeafAnt
from .checkpoint import RESUME_FORMAT, atomic_save, fingerprint, load_resume, restore_rng, rng_state, cpu_model_state
from .format import encode_batch, normalize_questions, serialize_state, slot_target_from, decision_target_from
from .losses import abstention_loss, decision_loss
from .model import correctness
from .train import TrainConfig, _is_hf, _pad_slot, _permute_item
from .util import native_cuda_bf16_supported


@dataclass
class MultiTaskConfig(TrainConfig):
    task_weights: Dict[str, float] = field(default_factory=dict)
    sampling: str = "proportional"
    val_fraction: float = 0.1
    nan_patience: int = 20
    freeze_encoder: bool = False
    max_batch_options: int = 192
    val_max_per_task: int = 200
    validation_every_steps: int = 200


def _task_of(row: Dict) -> str:
    return str(row.get("task") or "|".join(sorted(row.get("questions", {}))) or "default")


def _stratum_of(row):
    return _task_of(row), str(row.get("language") or "und")


def _split_per_task(rows, val_fraction, seed):
    """Keep every occurrence of a state on one side of the split."""
    if val_fraction <= 0:
        return list(range(len(rows))), []
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(serialize_state(row["state"]), []).append(i)
    by_task = {}
    for indices in groups.values():
        by_task.setdefault(_stratum_of(rows[indices[0]]), []).append(indices)
    rng = random.Random(seed)
    validation = set()
    for groups_ in by_task.values():
        rng.shuffle(groups_)
        n = min(max(1, int(len(groups_) * val_fraction)), max(0, len(groups_) - 1))
        for group in groups_[:n]:
            validation.update(group)
    return [i for i in range(len(rows)) if i not in validation], sorted(validation)


def split_training_rows(rows, cfg):
    train_ids, val_ids = _split_per_task(rows, cfg.val_fraction, cfg.seed)
    remaining = [rows[i] for i in train_ids]
    if cfg.calib_frac > 0 and len(remaining) >= 3:
        train_ids2, calib_ids = _split_per_task(remaining, cfg.calib_frac, cfg.seed + 17)
        calibration = [remaining[i] for i in calib_ids]
        training = [remaining[i] for i in train_ids2]
    else:
        training, calibration = remaining, []
    rng = random.Random(cfg.seed + 18)
    rng.shuffle(calibration)
    calibration = calibration[:cfg.calib_max]
    validation = [rows[i] for i in val_ids]
    return training, validation, calibration


def _validation_slices(rows, cfg):
    """Cap each task/language independently, without looking at model performance."""
    if cfg.val_max_per_task < 1:
        raise ValueError("validation sample cap must be positive")
    slices = {}
    for row in rows:
        slices.setdefault(_stratum_of(row), []).append(row)
    rng = random.Random(cfg.seed + 31)
    for key, values in slices.items():
        rng.shuffle(values)
        slices[key] = values[:cfg.val_max_per_task]
    return slices


def _validation_metrics(agent, slices):
    """Macro-average languages within a task; retain every language's point estimate."""
    from .evals import collect_predictions, metrics_from_predictions
    languages = {}
    for (task, language), rows in slices.items():
        report = metrics_from_predictions(collect_predictions(agent, rows, batch_size=1), task)
        languages.setdefault(task, {})[language] = report.get("overall", {}).get("accuracy", 0.0)
    tasks = {task: float(np.mean(list(values.values()))) for task, values in languages.items()}
    return tasks, languages


def _option_count(row):
    if row.get("questions") and isinstance(row["questions"], list):
        return sum(len(q["options"]) for q in row["questions"])
    return sum(2 if q.get("type") == "noul" else len(q.get("criteria", []))
               for q in row.get("questions", {}).values())


def _make_batches(rows, cfg, rng):
    if cfg.sampling not in {"uniform", "sqrt", "proportional"}:
        raise ValueError("sampling must be uniform, sqrt, or proportional")
    pools = {}
    for i, row in enumerate(rows):
        pools.setdefault(_task_of(row), []).append(i)
    if not pools:
        return []
    if cfg.sampling == "proportional":
        batches = []
        for pool in pools.values():
            order = list(pool)
            rng.shuffle(order)
            batches.extend(order[i:i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size))
        rng.shuffle(batches)
    else:
        tasks = sorted(pools)
        exponent = 0.0 if cfg.sampling == "uniform" else 0.5
        weights = [len(pools[t]) ** exponent for t in tasks]
        queues = {t: [] for t in tasks}
        batches = []
        for _ in range(max(1, math.ceil(len(rows) / cfg.batch_size))):
            task = rng.choices(tasks, weights=weights, k=1)[0]
            chosen = []
            while len(chosen) < min(cfg.batch_size, len(pools[task])):
                if not queues[task]:
                    queues[task] = list(pools[task])
                    rng.shuffle(queues[task])
                chosen.append(queues[task].pop())
            batches.append(chosen)
    bounded = []
    for batch in batches:
        chunk, options = [], 0
        for index in batch:
            count = _option_count(rows[index])
            if chunk and options + count > cfg.max_batch_options:
                bounded.append(chunk)
                chunk, options = [], 0
            chunk.append(index)
            options += count
        if chunk:
            bounded.append(chunk)
    return bounded


def resolve_amp(requested, device):
    if not str(device).startswith("cuda"):
        return "none"
    if requested == "auto":
        return "bf16" if native_cuda_bf16_supported() else "fp16"
    if requested == "bf16" and not native_cuda_bf16_supported():
        raise ValueError("this GPU does not support native bf16; choose fp16 (T4) or auto")
    if requested not in {"none", "fp16", "bf16"}:
        raise ValueError("amp must be auto, none, fp16, or bf16")
    return requested


def finetune_multitask(rows: List[Dict], cfg: MultiTaskConfig, agent: Optional[LeafAnt] = None,
                       out_dir: Optional[str] = None, resume: Optional[str] = None,
                       quiet: bool = False, validation_rows: Optional[List[Dict]] = None,
                       calibration_rows: Optional[List[Dict]] = None,
                       initialize_best_from_agent: bool = False) -> tuple:
    from .util import seed_everything
    from .calibrate import fit_temperature_map, fit_histogram_binning, fit_abstention_thresholds
    seed_everything(cfg.seed)
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.grad_accum < 1 or cfg.max_batch_options < 2 or cfg.validation_every_steps < 1:
        raise ValueError("epochs, batch_size, grad_accum and option budget must be positive")
    if not 0 <= cfg.val_fraction < 0.5 or not 0 <= cfg.calib_frac < 0.5:
        raise ValueError("validation and calibration fractions must be in [0, 0.5)")
    device = str(cfg.device)
    if agent is None:
        model_cfg = {"d_model": 128, "n_heads": 4, "set_layers": 1,
                     "tokenizer": {"kind": "hash", "vocab_size": 8192},
                     "tower": {"kind": "tiny", "vocab_size": 8192, "d_model": 128,
                               "n_layers": 3, "max_len": max(cfg.max_state_len + 2, cfg.max_opt_len)}}
        agent = LeafAnt.build(model_cfg, device)
    agent.model.to(device)
    agent.device = device
    tower_limit = int(getattr(agent.model.state_tower, "max_len", max(cfg.max_state_len + 2, cfg.max_opt_len)))
    state_budget = min(cfg.max_state_len, tower_limit - 2)
    option_budget = min(cfg.max_opt_len, tower_limit)
    agent.config.update(max_state_len=state_budget, max_opt_len=option_budget)
    agent.model.config.update(agent.config)
    if cfg.gradient_checkpointing and hasattr(agent.model.state_tower, "inner"):
        agent.model.state_tower.inner.gradient_checkpointing_enable()
    if cfg.freeze_encoder:
        for parameter in agent.model.state_tower.parameters():
            parameter.requires_grad_(False)

    if calibration_rows is not None:
        if validation_rows is None:
            raise ValueError("explicit calibration requires explicit validation rows")
        training, validation, calibration = list(rows), list(validation_rows), list(calibration_rows)
    else:
        training, validation, calibration = split_training_rows(rows, cfg)
    if validation_rows is not None:
        from .datasets import validate_rows
        validate_rows(validation_rows, "explicit validation", check_cross_split=[rows])
        validation = list(validation_rows)
    if calibration_rows is not None:
        from .datasets import validate_rows
        validate_rows(calibration_rows, "explicit calibration", check_cross_split=[rows, validation])
    items = []
    for row in training:
        qs = normalize_questions(row["questions"])
        if not qs:
            continue
        slot, level = slot_target_from(row.get("expected", {}), qs,
                                      cfg.label_smoothing, row.get("gold"))
        items.append({"state": row["state"], "questions": qs, "task": _task_of(row),
                      "slot_target": slot, "level_target": level,
                      "decision_target": decision_target_from(row.get("expected", {}), qs, slot)})
    if not items:
        raise ValueError("no training items remain after the held-out splits")

    encoder_ids = {id(p) for p in agent.model.state_tower.parameters()}
    encoder = [p for p in agent.model.parameters() if id(p) in encoder_ids and p.requires_grad]
    head = [p for p in agent.model.parameters() if id(p) not in encoder_ids and p.requires_grad]
    groups = []
    if encoder:
        groups.append({"params": encoder, "lr": cfg.hf_lr if _is_hf(agent.model) else cfg.lr})
    if head:
        groups.append({"params": head, "lr": cfg.lr})
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    plan_rng = random.Random(cfg.seed + 1)
    steps_total = sum(math.ceil(len(_make_batches(items, cfg, plan_rng)) / cfg.grad_accum)
                      for _ in range(cfg.epochs))
    warmup = min(cfg.warmup_steps, max(0, steps_total // 10))
    def lr_factor(step):
        if warmup and step < warmup:
            return max(1e-3, (step + 1) / warmup)
        progress = (step - warmup) / max(1, steps_total - warmup)
        return 0.01 + 0.99 * (1 + math.cos(math.pi * min(1.0, progress))) / 2
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    amp = resolve_amp(cfg.amp, device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")
    conf_signature = {k: v for k, v in vars(cfg).items()
                      if k not in {"max_steps", "max_seconds", "checkpoint_every_steps", "log_every", "device"}}
    from pathlib import Path
    from importlib.metadata import version, PackageNotFoundError
    try:
        hf_version = version("transformers")
    except PackageNotFoundError:
        hf_version = None
    code_files = ["agent.py", "backbone.py", "checkpoint.py", "format.py", "losses.py", "model.py", "multitask.py", "train.py", "calibrate.py", "inference_cache.py", "set_mixer.py", "joint_reader.py", "evals.py", "datasets.py", "util.py"]
    code_hash = fingerprint({name: (Path(__file__).parent / name).read_text(encoding="utf-8-sig") for name in code_files})
    signature = fingerprint({"rows": rows, "model": agent.config, "training": conf_signature,
                             "effective_amp": amp,
                             "validation_rows": validation_rows, "calibration_rows": calibration_rows,
                             "initialize_best_from_agent": initialize_best_from_agent,
                             "training_code": code_hash, "torch": str(torch.__version__), "transformers": hf_version}, sort_keys=False)
    history = {"loss": [], "steps": 0, "n_train": len(items), "n_items": len(items),
               "n_val": len(validation), "n_calib": len(calibration), "best_epoch": None,
               "best_score": None, "per_task_val_acc": {}, "per_task_loss": {},
               "per_task_language_val_acc": {},
               "nan_skips": 0, "gradient_overflow_skips": 0, "training_complete": False, "amp": amp}
    rng = random.Random(cfg.seed + 1)
    augmentation_rng = random.Random(cfg.seed + 2)
    epoch, cursor, batches = 0, 0, None
    ep_loss, n_ep, sums, counts = 0.0, 0, {}, {}
    best_weights = None
    if resume:
        saved = load_resume(resume, signature)
        agent.model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        epoch, cursor, batches = saved["epoch"], saved["next_batch"], saved["batches"]
        ep_loss, n_ep = saved["epoch_loss"], saved["epoch_count"]
        sums, counts = saved["task_loss"], saved["task_counts"]
        restore_rng(saved["rng"], rng)
        augmentation_rng.setstate(saved["augmentation_rng"])
        best_file = os.path.join(os.path.dirname(resume) if os.path.isfile(resume) else resume, "best.ckpt")
        if os.path.exists(best_file):
            best_saved = torch.load(best_file, map_location="cpu", weights_only=True)
            if best_saved.get("signature") == signature and best_saved.get("score") == history["best_score"]:
                best_weights = best_saved["model"]
        if best_weights is None and history["best_score"] is not None:
            history["unsynchronized_best_score"] = history["best_score"]
            history["best_score"], history["best_epoch"] = None, None
    # Fixed validation sample, chosen without looking at performance.
    val_slices = _validation_slices(validation, cfg)
    history["per_task_language_val_rows"] = {}
    for (task, language), task_rows in val_slices.items():
        history["per_task_language_val_rows"].setdefault(task, {})[language] = len(task_rows)

    def validate(selection_epoch=None):
        nonlocal best_weights
        agent.model.eval()
        # Existing checkpoint calibration must not affect selection of newly trained weights.
        old_maps = agent.tmap, agent.bmap, agent.atmap
        agent.tmap, agent.bmap, agent.atmap = {}, {}, {}
        try:
            metrics, language_metrics = _validation_metrics(agent, val_slices)
        finally:
            agent.tmap, agent.bmap, agent.atmap = old_maps
        history["per_task_val_acc"] = metrics
        history["per_task_language_val_acc"] = language_metrics
        score = float(np.mean(list(metrics.values()))) if metrics else None
        if score is not None and (history["best_score"] is None or score > history["best_score"]):
            history["best_score"], history["best_epoch"] = score, epoch if selection_epoch is None else selection_epoch
            best_weights = cpu_model_state(agent.model)
            if out_dir:
                atomic_save({"format": "leafant-best/1", "model": best_weights,
                             "score": score, "signature": signature}, os.path.join(out_dir, "best.ckpt"))
        agent.model.train()

    def save_resume(next_batch):
        if not out_dir:
            return
        payload = {"format": RESUME_FORMAT, "signature": signature, "epoch": epoch,
                   "next_batch": next_batch, "batches": batches,
                   "model": agent.model.state_dict(), "opt": opt.state_dict(),
                   "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                   "rng": rng_state(rng), "augmentation_rng": augmentation_rng.getstate(),
                   "history": history, "config": vars(cfg),
                   "epoch_loss": ep_loss, "epoch_count": n_ep, "task_loss": sums, "task_counts": counts}
        atomic_save(payload, os.path.join(out_dir, "last.ckpt"))
        agent.save(out_dir)

    started = time.monotonic()
    if initialize_best_from_agent and not resume:
        validate(selection_epoch=-1)
        history["warm_start_initial_score"] = history["best_score"]
    stopped, nan_run = False, 0
    agent.model.train()
    opt.zero_grad(set_to_none=True)
    while epoch < cfg.epochs and not stopped:
        if batches is None:
            batches = _make_batches(items, cfg, rng)
            cursor = 0
        while cursor < len(batches):
            chunk = [items[i] for i in batches[cursor]]
            if cfg.shuffle_options:
                chunk = [_permute_item(item, augmentation_rng) for item in chunk]
            batch = encode_batch(agent.tokenizer, [item["state"] for item in chunk],
                                 [item["questions"] for item in chunk],
                                 max_state_len=state_budget, max_opt_len=option_budget, device=device,
                                 separate_questions=agent.config.get("separate_question_encoding", False),
                                 max_question_len=min(agent.config.get("max_question_len", 128), tower_limit))
            kmax = int(batch.q_k.max().item())
            batch.slot_target = torch.cat([_pad_slot(it["slot_target"], kmax) for it in chunk]).to(device)
            batch.level_target = torch.cat([it["level_target"] for it in chunk]).to(device)
            batch.decision_target = torch.cat([it["decision_target"] for it in chunk]).to(device)
            group_start = cursor - cursor % cfg.grad_accum
            divisor = min(cfg.grad_accum, len(batches) - group_start)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                                dtype=amp_dtype, enabled=amp != "none"):
                out = agent.model(batch)
                losses = decision_loss(out, batch, cfg.brier_w, cfg.rps_w)
                correct = correctness(out["dprobs"].detach(), batch, out)
                weight = float(cfg.task_weights.get(chunk[0]["task"], 1.0))
                loss = losses["total"] * weight + cfg.abstain_w * abstention_loss(out["act_logits"], correct)
            if not torch.isfinite(loss):
                history["nan_skips"] += 1
                nan_run += 1
                opt.zero_grad(set_to_none=True)
                if nan_run >= cfg.nan_patience:
                    raise FloatingPointError(f"{nan_run} consecutive NaN/Inf losses")
                cursor += 1
                continue
            nan_run = 0
            scaler.scale(loss / divisor).backward()
            value = float(loss.detach())
            task = chunk[0]["task"]
            sums[task], counts[task] = sums.get(task, 0.0) + value, counts.get(task, 0) + 1
            ep_loss, n_ep = ep_loss + value, n_ep + 1
            cursor += 1
            if cursor % cfg.grad_accum == 0 or cursor == len(batches):
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                if not scaler.is_enabled() and not torch.isfinite(norm):
                    raise FloatingPointError("non-finite gradients; reduce the learning rate")
                old_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    sched.step()
                    history["steps"] += 1
                else:
                    history["gradient_overflow_skips"] = history.get("gradient_overflow_skips", 0) + 1
                step = history["steps"]
                if not quiet and step % cfg.log_every == 0:
                    print(f"epoch {epoch + 1}/{cfg.epochs} step {step} loss {ep_loss / max(1,n_ep):.4f}", flush=True)
                due = cfg.checkpoint_every_steps and step and step % cfg.checkpoint_every_steps == 0
                reached = (cfg.max_steps is not None and step >= cfg.max_steps) or (
                    cfg.max_seconds is not None and time.monotonic() - started >= cfg.max_seconds)
                if due or reached:
                    if reached or step % cfg.validation_every_steps == 0:
                        validate()
                    save_resume(cursor)
                if reached:
                    stopped = True
                    break
        if cursor == len(batches):
            history["loss"].append(ep_loss / max(1, n_ep))
            history["per_task_loss"] = {t: sums[t] / counts[t] for t in sums}
            validate()
            epoch += 1
            cursor, batches, ep_loss, n_ep, sums, counts = 0, None, 0.0, 0, {}, {}
            history["training_complete"] = epoch >= cfg.epochs
            save_resume(0)
    agent.model.eval()
    if best_weights is not None:
        agent.model.load_state_dict(best_weights)
    records = agent.calibration_records(calibration, batch_size=cfg.batch_size,
                                        max_batch_options=cfg.max_batch_options) if calibration else []
    fitted = fit_temperature_map(records)
    bmap = fit_histogram_binning(records, fitted["temperature"])
    atmap = fit_abstention_thresholds(records, fitted["temperature"])
    agent.calibration = {"temperature": fitted["temperature"], "temperature_report": fitted["report"],
                         "binning": bmap, "abstention": atmap, "selection_score": history["best_score"],
                         "n_calibration_rows": len(calibration)}
    agent.tmap, agent.bmap, agent.atmap = fitted["temperature"], bmap, atmap
    history["calibration"] = fitted["report"]
    history["elapsed_seconds"] = round(time.monotonic() - started, 1)
    if out_dir:
        agent.save(out_dir)
    return agent, history
