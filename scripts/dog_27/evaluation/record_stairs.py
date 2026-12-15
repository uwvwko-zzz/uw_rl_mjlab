"""Record the existing staircase evaluation scenes, one CPU policy at a time."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sim2sim.dog27.common import player as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="JSON from evaluate_stairs.py")
    for path in parser.parse_args().reports:
        directory, stem = path.parent, path.stem
        report = json.loads(path.read_text())
        width = report["stair_width"]
        steps, rise, tread = report["steps"], report["step_height"], report["tread"]
        top_z = steps * rise
        policy = Path(report["policy"])
        model = mujoco.MjModel.from_xml_path(str(directory / f"{stem}.xml"))
        robot = p.Player(model, policy, (0.0, 0.0, 0.5, 0.0))
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [2.5, 0.0, 1.1]
        camera.distance, camera.azimuth, camera.elevation = 7.0, 110.0, -25.0
        ids = [model.body(f"{leg}_foot").id for leg in ("FR", "FL", "RR", "RL")]
        stopped, best_hold, hold = False, 0, 0
        output = directory / f"{stem}_vx05.mp4"
        with (
            mujoco.Renderer(model, height=360, width=640) as renderer,
            imageio.get_writer(
                output,
                fps=25,
                codec="libx264",
                quality=7,
                ffmpeg_params=["-threads", "1", "-movflags", "+faststart"],
                macro_block_size=8,
            ) as writer,
        ):
            for tick in range(600):  # 12 seconds at the unchanged 50 Hz control rate.
                robot.step(np.array([0.0 if stopped else 0.5, 0.0, 0.0], np.float32))
                wheels = robot.data.xpos[ids]
                quat = robot.data.qpos[3:7]
                on_top = (
                    (wheels[:, 0] > 1.05 + steps * tread).all()
                    and (np.abs(wheels[:, 1]) < width / 2 - 0.05).all()
                    and (wheels[:, 2] - 0.097 > top_z - 0.04).all()
                    and (wheels[:, 2] - 0.097 < top_z + 0.08).all()
                    and 1 - 2 * (quat[1] ** 2 + quat[2] ** 2) > 0.8
                )
                stopped |= on_top
                hold = hold + 1 if on_top else 0
                best_hold = max(best_hold, hold)
                if tick % 2 == 1:
                    renderer.update_scene(robot.data, camera=camera)
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 640, 45), fill="black")
                    draw.text(
                        (8, 5),
                        f"{steps} steps | rise {rise:.2f} m | tread {tread:.2f} m | width {width:.1f} m",
                        fill="white",
                    )
                    draw.text(
                        (8, 23),
                        f"t={(tick + 1) * 0.02:.2f}s | vx={0.0 if stopped else 0.5:.1f} m/s | top hold={best_hold * 0.02:.2f}s",
                        fill="white",
                    )
                    writer.append_data(np.asarray(frame))
                    if tick == 149:
                        frame.save(directory / f"{stem}_preview.png")
        print(output, "top_hold_seconds=", best_hold * 0.02, flush=True)


if __name__ == "__main__":
    main()
