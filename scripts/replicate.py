"""Use the original cell implementation in a separate archive."""
import sys
from pathlib import Path

from scripts.run_experiments import run
from verdict.model import Decoder, MODELS
from verdict.replication import samples
from verdict.task import TASKS

RAW = Path("results/v2/raw")

if __name__ == "__main__":
    name = sys.argv[1]
    assert name in MODELS
    data = {t: samples(t) for t in TASKS}
    model = Decoder(name)
    for split in ("tuning", "test"):
        run(name, split, model, raw=RAW, source=data)
