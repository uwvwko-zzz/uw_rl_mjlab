"""Native MuJoCo GUI for Dog27 stepping-stone vision ONNX (proprio + depth)."""

from pathlib import Path
import argparse, os, sys, time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if "--headless" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
from sim2sim.dog27.common import player as shared
from src.assets.robots.dog27.stones_vision import stone_layout


from sim2sim.dog27.common.vision import VisionPlayer, add_depth_camera


def build_scene(output, difficulty=1.0):
    output.mkdir(parents=True, exist_ok=True)
    robot = output / "robot.xml"
    shared.prepare_robot(robot)
    add_depth_camera(robot)
    # Keep CPU deployment independent of Torch/mjlab.
    import xml.etree.ElementTree as E

    root = E.Element("mujoco", model="stepping_stones")
    world = E.SubElement(root, "worldbody")

    def box(name, pos, size, color):
        E.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            rgba=color,
            condim="3",
            friction="1 .005 .0001",
        )

    centres, size, height = stone_layout(difficulty)
    box("floor", [4, 4, -0.05], [4, 4, 0.05], ".22 .22 .22 1")
    box("entry", [1.4, 4, height / 2], [0.4, 0.4, height / 2], ".35 .62 .2 1")
    box("exit", [4.1, 4, height / 2], [0.4, 0.4, height / 2], ".35 .62 .2 1")
    for i, (x, y) in enumerate(centres):
        box(
            f"stone_{i}",
            [1 + x, 4 + y, height / 2],
            [size / 2, size / 2, height / 2],
            ".35 .62 .2 1",
        )
    terrain = output / "stones.xml"
    E.ElementTree(root).write(terrain, encoding="utf-8", xml_declaration=True)
    scene = shared.compose_scene(
        robot,
        {"stones": shared.MapSpec(terrain, minimum_box_half_thickness=0.0)},
        output / "scene.xml",
        robot_body_name="base_link",
    )
    return scene, (1.4, 4.0, height + 0.5, 0.0)


def main(*, default_onnx=ROOT / "logs/dog_27/vision/stones_2000.onnx", rc_student=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=default_onnx, required=default_onnx is None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--vx", type=float, default=0.25 if rc_student else 0.0)
    if rc_student:
        parser.set_defaults(difficulty=1.0)
    else:
        parser.add_argument("--difficulty", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 <= args.difficulty <= 1:
        parser.error("--difficulty 必须在0～1之间")
    if not args.onnx.is_file():
        parser.error(f"找不到 ONNX 模型: {args.onnx}")
    scene_name = "rc27_stones_student" if rc_student else "stones_vision"
    scene, spawn = build_scene(
        Path(__file__).resolve().parents[1] / "generated" / scene_name, args.difficulty
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    player = VisionPlayer(model, args.onnx, spawn)

    class RcStudentCommands(shared.Commands):
        def on_key(self, code):
            # The Student has only been trained on forward obstacle traversal.
            if code not in (ord("W"), ord("S"), ord("X"), ord("R"), ord(" ")):
                return
            if code in (ord("W"), ord("S")):
                self.value[0] = np.clip(
                    self.value[0] + (0.05 if code == ord("W") else -0.05), 0.0, 0.35
                )
                print(f"[command] vx={self.value[0]:.2f} m/s")
                return
            super().on_key(code)

    if rc_student and not 0.0 <= args.vx <= 0.35:
        parser.error("--vx 必须在 0～0.35 m/s 之间")
    commands = (RcStudentCommands if rc_student else shared.Commands)(
        np.array([args.vx, 0, 0], np.float32)
    )
    viewer = None
    if not args.headless:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, player.data, key_callback=commands.on_key)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = player.base_id
        viewer.cam.distance = 2.8
        viewer.cam.elevation = -35
        viewer.cam.azimuth = 105
    duration = args.duration or (10.0 if args.headless else 0.0)
    print(f"[policy] {args.onnx} | 深度历史 {player.depth_lags}", flush=True)
    if rc_student:
        print(
            "RC27 Student | W/S 调前进速度 X 清零指令 空格暂停 R 重置；左下角为最新深度帧",
            flush=True,
        )
    else:
        print(
            "视觉梅花桩 | W/S 前后 A/D 侧移 Q/E 转向 X 清零指令 R 重置；左下角为最新深度帧",
            flush=True,
        )
    start = time.perf_counter()
    tick = 0
    try:
        while viewer is None or viewer.is_running():
            elapsed = time.perf_counter() - start
            if duration and elapsed >= duration:
                break
            if commands.reset:
                player.reset()
                commands.reset = False
            if not commands.paused:
                player.step(commands.value)
            if not player.finite():
                raise FloatingPointError("仿真状态非有限")
            if viewer:
                gray = np.uint8(255 * np.clip((0.65 - player.frame[0, 0]) / 0.55, 0.0, 1.0))
                pixels = np.repeat(np.repeat(gray, 4, axis=0), 4, axis=1)
                pixels = np.repeat(pixels[..., None], 3, axis=2)
                viewer.set_images((mujoco.MjrRect(0, 0, pixels.shape[1], pixels.shape[0]), pixels))
                viewer.sync()
            if tick % 50 == 0:
                print(
                    f"t={tick * 0.02:.1f}s pos={player.data.qpos[:3].round(3)} cmd={commands.value}",
                    flush=True,
                )
            tick += 1
            delay = start + tick * 0.02 - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer:
            viewer.close()
        player.close()


if __name__ == "__main__":
    main()
