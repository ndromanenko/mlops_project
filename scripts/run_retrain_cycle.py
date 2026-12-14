import argparse
import json

from ml_core import cycle
from ml_core.logger_config import setup_logger

parser = argparse.ArgumentParser()
parser.add_argument("--force", action="store_true")
parser.add_argument("--check", action="store_true")
args = parser.parse_args()

setup_logger()
result = cycle.check_retrain(args.force) if args.check else cycle.run_cycle(args.force)
print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
