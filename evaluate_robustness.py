"""Entry point: robustness evaluation on transformed copies of held-out test images.

See app/robustness/cli.py and docs/robustness_testing.md.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.robustness.cli import main

if __name__ == "__main__":
    sys.exit(main())
