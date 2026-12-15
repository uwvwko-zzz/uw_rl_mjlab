"""Launch Dog27 browser GUI playback (no training)."""
from pathlib import Path
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault("MUJOCO_GL", "egl")
from sim2sim.dog27.common.player import main
if __name__ == "__main__":
    main()
