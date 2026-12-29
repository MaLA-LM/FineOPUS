from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def barrier() -> None:
    if distributed():
        dist.barrier()


def latest_checkpoint(run_dir: Path) -> Path | None:
    pointer = run_dir / "checkpoints/latest.txt"
    if not pointer.is_file():
        return None
    candidate = run_dir / "checkpoints" / pointer.read_text(encoding="utf-8").strip()
    return candidate if (candidate / "state.pt").is_file() else None


def save_checkpoint(
    run_dir: Path,
    step: int,
    model,
    optimizer,
    scheduler,
    rank: int,
    keep_last: int = 2,
    extra_state: dict | None = None,
) -> Path:
    """Save a resumable distributed checkpoint.

    Only rank 0 writes model/optimizer/scheduler state; every rank writes its
    RNG state. ``extra_state`` stores early-stopping state so a requeued job
    resumes with exactly the same patience counter and best validation value.
    """
    checkpoint_dir = run_dir / "checkpoints" / f"step-{step:09d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
        },
        checkpoint_dir / f"rng-rank{rank:03d}.pt",
    )
    barrier()
    if rank == 0:
        unwrapped = model.module if hasattr(model, "module") else model
        temporary = checkpoint_dir / "state.pt.tmp"
        torch.save(
            {
                "step": step,
                "model": unwrapped.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "extra_state": dict(extra_state or {}),
            },
            temporary,
        )
        os.replace(temporary, checkpoint_dir / "state.pt")
        pointer = run_dir / "checkpoints/latest.txt"
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer_tmp = pointer.with_suffix(".tmp")
        pointer_tmp.write_text(checkpoint_dir.name + "\n", encoding="utf-8")
        os.replace(pointer_tmp, pointer)
        checkpoints = sorted(
            path
            for path in checkpoint_dir.parent.glob("step-*")
            if (path / "state.pt").is_file()
        )
        for old in checkpoints[:-keep_last]:
            shutil.rmtree(old)
    barrier()
    return checkpoint_dir


def load_checkpoint(
    checkpoint_dir: Path, model, optimizer, scheduler, rank: int
) -> tuple[int, dict]:
    state = torch.load(checkpoint_dir / "state.pt", map_location="cpu", weights_only=False)
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng = torch.load(
        checkpoint_dir / f"rng-rank{rank:03d}.pt",
        map_location="cpu",
        weights_only=False,
    )
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"])
    return int(state["step"]), dict(state.get("extra_state", {}))
