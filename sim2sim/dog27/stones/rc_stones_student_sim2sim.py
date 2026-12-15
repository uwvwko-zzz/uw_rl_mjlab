"""Run the four-frame Dog27 Student on the original-size RC27 stones in MuJoCo."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


from sim2sim.dog27.stones.stones_sim2sim import main


if __name__ == "__main__":
    main(rc_student=True)
