"""Launch the dedicated flat-ground Dog27-RunJump browser demo."""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from sim2sim.dog27.jump.jump_player import main

if __name__ == '__main__':
    main()
