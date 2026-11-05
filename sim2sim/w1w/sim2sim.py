"""Run as a file or with python -m sim2sim.w1w.sim2sim."""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("MUJOCO_GL", "egl")
from sim2sim.w1w.player import main

if __name__ == "__main__":
    main()
