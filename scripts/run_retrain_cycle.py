import argparse
import json
import sys
from contextlib import redirect_stdout

from ml_core import cycle, settings
from ml_core.logger_config import setup_logger
from ml_core.model import MODEL_TYPES

parser = argparse.ArgumentParser()
parser.add_argument("--force", action="store_true")
parser.add_argument("--check", action="store_true")
choices = ("auto",) + MODEL_TYPES
parser.add_argument("--model", choices=choices, default=settings.RETRAIN_MODEL,
                    help="auto сравнивает все три модели, остальные варианты обучают одну")
args = parser.parse_args()
if args.model not in choices:
    parser.error(f"Неизвестный RETRAIN_MODEL: {args.model}")

setup_logger()
with redirect_stdout(sys.stderr):
    result = cycle.check_retrain(args.force) if args.check else cycle.run_cycle(args.force, args.model)
print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
