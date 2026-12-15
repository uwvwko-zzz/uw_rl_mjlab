"""Shared depth camera and ONNX vision player."""

import json, os, sys

if "--headless" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
import onnxruntime as ort
from sim2sim.dog27.common import player as shared
from src.assets.robots.dog27.stones_vision import (
    VISION_CONTRACT,
    CAMERA_NAME,
    CAMERA_POS,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FOVY,
    DEPTH_NEAR,
    DEPTH_FAR,
    DEPTH_HISTORY_LAGS,
    camera_quat,
)


def add_depth_camera(robot, *, pos=CAMERA_POS, quat=None, fovy=CAMERA_FOVY, name=CAMERA_NAME):
    import xml.etree.ElementTree as ET

    tree = ET.parse(robot)
    body = tree.getroot().find(".//body[@name='base_link']")
    ET.SubElement(
        body,
        "camera",
        name=name,
        pos=" ".join(map(str, pos)),
        quat=" ".join(map(str, camera_quat() if quat is None else quat)),
        fovy=str(fovy),
    )
    tree.write(robot, encoding="utf-8", xml_declaration=True)


class VisionPlayer(shared.Player):
    def __init__(
        self,
        model,
        policy,
        spawn,
        *,
        contract=VISION_CONTRACT,
        camera_pos=CAMERA_POS,
        camera_quat_wxyz=None,
        camera_fovy=CAMERA_FOVY,
        camera_name=CAMERA_NAME,
    ):
        super().__init__(model, None, spawn)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(policy), sess_options=options, providers=["CPUExecutionProvider"]
        )
        meta = session.get_modelmeta().custom_metadata_map
        if meta.get("policy_contract") != contract:
            raise ValueError(f"需要视觉模型协议 {contract}")
        self.depth_lags = tuple(json.loads(meta.get("depth_history_lags", "[0]")))
        if self.depth_lags not in ((0,), DEPTH_HISTORY_LAGS):
            raise ValueError("不支持的深度历史间隔")
        if {i.name: i.shape for i in session.get_inputs()} != {
            "obs": [1, 265],
            "depth": [1, len(self.depth_lags), CAMERA_HEIGHT, CAMERA_WIDTH],
        }:
            raise ValueError("视觉模型输入与深度历史配置不符")
        if session.get_outputs()[0].shape != [1, 16]:
            raise ValueError("模型动作维度必须为16")
        expected = (
            "base_ang_vel,projected_gravity,command,joint_pos,joint_vel,wheel_joint_vel,actions"
        )
        if meta.get("observation_names") != expected:
            raise ValueError("观测顺序不匹配")
        if not np.allclose(json.loads(meta["camera_pos"]), camera_pos) or not np.allclose(
            json.loads(meta["camera_quat"]),
            camera_quat() if camera_quat_wxyz is None else camera_quat_wxyz,
        ):
            raise ValueError("相机安装参数不匹配")
        if (
            float(meta["camera_fovy"]) != camera_fovy
            or float(meta["depth_far"]) != DEPTH_FAR
            or float(meta["depth_near"]) != DEPTH_NEAR
        ):
            raise ValueError("相机内参或深度处理不匹配")
        names = meta["joint_names"].split(",")
        defaults = dict(zip(names, np.fromstring(meta["default_joint_pos"], sep=",")))
        if not np.allclose(
            [defaults[n] for n in self.profile.leg_joints], self.profile.default_q, atol=0.00051
        ):
            raise ValueError("参考角不匹配")
        if not np.allclose(np.fromstring(meta["action_scale"], sep=","), self.profile.leg_scale):
            raise ValueError("动作尺度不匹配")
        if not np.array_equal(
            np.fromstring(meta["observation_terms_history_length"], sep=","), np.full(7, 5)
        ):
            raise ValueError("历史帧不匹配")
        # MuJoCo stores znear as a fraction of scene extent. Keep a 2 cm
        # physical near plane so the front hips remain visible as in training.
        model.vis.map.znear = 0.02 / model.stat.extent
        self.renderer = mujoco.Renderer(model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)
        self.renderer.enable_depth_rendering()
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[[0, 2, 3]] = 1
        self.obs = shared.ActorObservation(self.profile, include_phase=False)
        self.input_name = "obs"
        self.output_name = session.get_outputs()[0].name
        self.frame = np.ones((1, len(self.depth_lags), CAMERA_HEIGHT, CAMERA_WIDTH), np.float32)
        self.depth_history = []
        self.camera_name = camera_name
        owner = self

        class DepthSession:
            def run(self, outputs, inputs):
                return session.run(outputs, {**inputs, "depth": owner.frame})

        self.session = DepthSession()

    def reset(self):
        super().reset()
        self.depth_history = []

    def step(self, command, runtime=None, state=None):
        self.renderer.update_scene(self.data, camera=self.camera_name, scene_option=self.option)
        depth = self.renderer.render()
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, DEPTH_FAR)
        image = (np.clip(depth, DEPTH_NEAR, DEPTH_FAR) / DEPTH_FAR).astype(np.float32)
        self.depth_history.insert(0, image)
        del self.depth_history[self.depth_lags[-1] + 1 :]
        self.frame = np.stack(
            [self.depth_history[min(lag, len(self.depth_history) - 1)] for lag in self.depth_lags]
        )[None]
        super().step(command, runtime, state)

    def close(self):
        self.renderer.close()
