import os
import math
import time
from contextlib import nullcontext
import numpy as np
import torch
from model import Panther, PantherConfig

DATA_DIR="data"
SAVE_DIR="checkpoints"

BATCH_SIZE=16
GRAD_ACCUM_STEPS = 4
BLOCK_SIZE=1024

MAX_STEPS = 5000
LEARNING_RATE = 6e-4
MIN_LR = 6e-5
WARMUP_STEPS = 200

EVAL_INTERVAL = 250
EVAL_STEPS = 20

def get_batch(split, device):
    path = os.path.join(DATA_DIR, f"{split}.bin")
    data = np.memmap(path, dtype=np.uint16, mode="r")

    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))

    x = torch.stack([torch.from_numpy(data[i: i + BLOCK_SIZE].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i+1+BLOCK_SIZE].astype(np.int64))for i in ix])

    return x.to(device), y.to(device)

def get_lr(step):
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS

    if step >= MAX_STEPS:
        return MIN_LR

    progress = (step - WARMUP_STEPS) / (MAX_STEPS-WARMUP_STEPS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + coeff * (LEARNING_RATE - MIN_LR)

@torch.no_grad()
def estimate_loss(model, device, ctx):
    model.eval()
    results = {}
    for split in ["train", "val"]:
        losses = []
        for _ in range(EVAL_STEPS):
            x, y = get_batch(split, device)
            with ctx:
                _, loss = model(x, y)
            losses.append(loss.item())
        results[split] = sum(losses) / len(losses)
    model.train()
    return results



def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif device == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32

    ctx = torch.amp.autocast(device_type="cuda", dtype=dtype) if device == "cuda" else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    print(f"Training Panther on {device} ({dtype})")

    config = PantherConfig(block_size=BLOCK_SIZE)
    model = Panther(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Panther parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1)

    start_step = 0
    best_val_loss = float("inf")
    latest_path = os.path.join(SAVE_DIR, "latest.pt")
    if os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt["best_val_loss"]
        print(f"Resumed from step {start_step} (best val loss: {best_val_loss})")

    t0 = time.time()
    for step in range(start_step, MAX_STEPS):
        lr=get_lr(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
            losses = estimate_loss(model, device, ctx)
            dt = time.time() - t0
            print(f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | lr {lr:.2e} | {dt:.1f}s")
            t0 = time.time()

            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config.__dict__,
                "step": step,
                "best_val_loss": min(best_val_loss, losses["val"])
            }

            torch.save(ckpt, latest_path)
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save(ckpt, os.path.join(SAVE_DIR, "best.pt"))

        optimizer.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM_STEPS):
            x, y = get_batch("train", device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / GRAD_ACCUM_STEPS
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

    print("Training complete! Saved best model to checkpoints/best.pt")

if __name__ == "__main__":
    main()
