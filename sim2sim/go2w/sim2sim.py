"""Launch the Go2W blind policy in MuJoCo.

Run from the project root with ``python sim2sim/go2w/sim2sim.py``. Use ``--help`` for
terrain, policy, and velocity options.
"""

from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
if "--gui" in sys.argv:
  os.environ.setdefault("MUJOCO_GL", "egl")

from sim2sim.go2w.player import main


if __name__ == "__main__":
  main()
