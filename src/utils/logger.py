import json
import logging
import time
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter


class ExpLogger:
    """Structured experiment logger: TensorBoard + JSON log + console.

    Each experiment gets its own subdirectory under work_dir:
        work_dir/
            run_<timestamp>/
                events.out.tfevents.*   ← TensorBoard
                metrics.jsonl           ← one JSON object per epoch
                config.json             ← hyperparameters snapshot
                train.log               ← plain text console mirror

    Multiple runs in the same work_dir are automatically compared
    in TensorBoard (launch with: tensorboard --logdir work_dirs/).

    Args:
        work_dir: base directory (e.g. "work_dirs/kvasir_full")
        cfg_dict: hyperparameter dict to snapshot
        run_name: optional explicit run name; defaults to timestamp
    """

    def __init__(self, work_dir: str, cfg_dict: dict, run_name: str | None = None):
        ts = time.strftime("%Y%m%d_%H%M%S")
        name = run_name or f"run_{ts}"
        self.run_dir = Path(work_dir) / name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.run_dir))
        self.jsonl = open(self.run_dir / "metrics.jsonl", "w", encoding="utf-8")

        (self.run_dir / "config.json").write_text(
            json.dumps(cfg_dict, indent=2, default=str), encoding="utf-8"
        )

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(message)s",
            datefmt="%H:%M:%S",
            handlers=[
                logging.FileHandler(self.run_dir / "train.log", encoding="utf-8"),
                logging.StreamHandler(),
            ],
            force=True,
        )
        self._log = logging.getLogger(__name__)
        self._log.info(f"Run dir: {self.run_dir}")
        self._log.info(f"Config: {json.dumps(cfg_dict, default=str)}")

    def log_step(self, step: int, loss: float):
        self.writer.add_scalar("train/loss_step", loss, step)

    def log_epoch(self, epoch: int, train_loss: float, metrics: dict | None = None):
        self.writer.add_scalar("train/loss_epoch", train_loss, epoch)
        row = {"epoch": epoch, "train_loss": round(train_loss, 6)}

        if metrics:
            for k, v in metrics.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)
                row[f"val_{k}"] = round(float(v), 6)

        self.jsonl.write(json.dumps(row) + "\n")
        self.jsonl.flush()

        parts = [f"epoch={epoch}", f"loss={train_loss:.4f}"]
        if metrics:
            parts += [f"{k}={v:.4f}" for k, v in metrics.items()]
        self._log.info("  ".join(parts))

    def info(self, msg: str):
        self._log.info(msg)

    def close(self):
        self.writer.close()
        self.jsonl.close()
