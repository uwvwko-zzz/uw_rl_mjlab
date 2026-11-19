"""Run the four-frame Dog27 Student on the original-size RC27 stones in MuJoCo."""
from pathlib import Path

if __package__:
    from .stones_sim2sim import ROOT, main
else:
    from stones_sim2sim import ROOT, main


if __name__ == '__main__':
    main(default_onnx=Path(ROOT, 'artifacts/dog27_rc_stones_student_history4/policy.onnx'),
         rc_student=True)
