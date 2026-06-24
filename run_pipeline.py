"""Single-command pipeline runner — executes all stages in sequence."""
import logging
import time

from src.preprocess import run as preprocess
from src.train import train
from src.evaluate import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger(__name__)


def main() -> None:
    stages = [
        ("Preprocessing", preprocess),
        ("Training", train),
        ("Evaluation", evaluate),
    ]

    total_start = time.time()
    for name, fn in stages:
        log.info("─" * 44)
        log.info("  %s", name)
        log.info("─" * 44)
        stage_start = time.time()
        fn()
        log.info("  ✓ %s done in %.1fs", name, time.time() - stage_start)

    log.info("─" * 44)
    log.info("  Pipeline complete in %.1fs", time.time() - total_start)
    log.info("─" * 44)


if __name__ == "__main__":
    main()
