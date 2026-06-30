"""Only difficulty selection. Save aggregate counts for the protocol."""
import sys
from verdict.task import items
from verdict.model import Decoder

if __name__ == "__main__":
    model = Decoder(sys.argv[1])
    for task, levels in [("addition", [0, 1]), ("lookup", [2, 4])]:
        if len(sys.argv) > 2:
            levels = [3] if task == "lookup" else []
        for level in levels:
            rows = items(task, "calibration", 10, level)
            predictions = model.answer([r["prompt"] for r in rows])
            hits = sum(a.strip() == r["gold"] for (a, _), r in zip(predictions, rows))
            print(sys.argv[1], task, level, hits, "/ 10", flush=True)
