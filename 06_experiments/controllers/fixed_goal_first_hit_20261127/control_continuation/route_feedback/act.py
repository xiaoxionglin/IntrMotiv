"""Install query-local feedback in the frozen full-time native retrieval controller."""
from functools import partial
from pathlib import Path
import sys
import native
from feedback import FeedbackRoutes

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    mode, block = sys.argv[1], int(sys.argv[2])
    if mode not in ("repair", "observe"):
        raise ValueError(f"Unknown feedback mode {mode}")
    native.RouteLibrary = partial(FeedbackRoutes, feedback=mode == "repair")
    native.HERE = HERE/mode
    native.run(block, "route", list(map(int, sys.argv[3:])))
