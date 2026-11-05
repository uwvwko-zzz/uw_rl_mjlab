"""Record the existing staircase evaluation scenes, one CPU policy at a time."""
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from . import player as p


def main():
    directory = p.ROOT / 'sim2sim/dog27/generated/evaluation'
    for stem, width in [('stairs20_10steps_width12_20261101', 1.2),
                        ('stairs20_10steps_20261101', 4.0)]:
        report = json.loads((directory / f'{stem}.json').read_text())
        policy = Path(report['policy'])
        model = mujoco.MjModel.from_xml_path(str(directory / f'{stem}.xml'))
        robot = p.Player(model, policy, (0., 0., .5, 0.))
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [2.5, 0., 1.1]
        camera.distance, camera.azimuth, camera.elevation = 7., 110., -25.
        ids = [model.body(f'{leg}_foot').id for leg in ('FR', 'FL', 'RR', 'RL')]
        stopped, best_hold, hold = False, 0, 0
        output = directory / f'{stem}_vx05.mp4'
        with mujoco.Renderer(model, height=360, width=640) as renderer, imageio.get_writer(
            output, fps=25, codec='libx264', quality=7,
            ffmpeg_params=['-threads', '1', '-movflags', '+faststart'],
            macro_block_size=8,
        ) as writer:
            for tick in range(600):  # 12 seconds at the unchanged 50 Hz control rate.
                robot.step(np.array([0. if stopped else .5, 0., 0.], np.float32))
                wheels = robot.data.xpos[ids]
                quat = robot.data.qpos[3:7]
                on_top = ((wheels[:, 0] > 4.05).all()
                          and (np.abs(wheels[:, 1]) < width / 2 - .05).all()
                          and (wheels[:, 2] - .097 > 1.96).all()
                          and (wheels[:, 2] - .097 < 2.08).all()
                          and 1 - 2 * (quat[1]**2 + quat[2]**2) > .8)
                stopped |= on_top
                hold = hold + 1 if on_top else 0
                best_hold = max(best_hold, hold)
                if tick % 2 == 1:
                    renderer.update_scene(robot.data, camera=camera)
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 640, 45), fill='black')
                    draw.text((8, 5), f'10 steps | rise 0.20 m | tread 0.30 m | width {width:.1f} m', fill='white')
                    draw.text((8, 23), f't={(tick+1)*.02:.2f}s | vx={0. if stopped else .5:.1f} m/s | top hold={best_hold*.02:.2f}s', fill='white')
                    writer.append_data(np.asarray(frame))
                    if tick == 149:
                        frame.save(directory / f'{stem}_preview.png')
        print(output, 'top_hold_seconds=', best_hold * .02, flush=True)


if __name__ == '__main__':
    main()
