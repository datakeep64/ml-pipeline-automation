"""Single-command pipeline runner — executes all stages in sequence."""
import time

from src.preprocess import run as preprocess
from src.train import train
from src.evaluate import evaluate


def main() -> None:
    stages = [
        ("Preprocessing", preprocess),
        ("Training", train),
        ("Evaluation", evaluate),
    ]

    total_start = time.time()
    for name, fn in stages:
        print(f"\n{'─' * 44}")
        print(f"  {name}")
        print(f"{'─' * 44}")
        stage_start = time.time()
        fn()
        print(f"  ✓ Done in {time.time() - stage_start:.1f}s")

    print(f"\n{'─' * 44}")
    print(f"  Pipeline complete in {time.time() - total_start:.1f}s")
    print(f"{'─' * 44}\n")


if __name__ == "__main__":
    main()
