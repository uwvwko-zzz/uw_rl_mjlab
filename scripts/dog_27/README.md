# Dog27 姿态任务 PT 转 ONNX

使用训练时的 mjlab 1.6 环境运行。脚本只导出 `Dog27-Flat-Posture`，不训练；包含观测归一化及 sim2sim 所需元数据，并自动核验 PT/ONNX 数值一致性。

```bash
# 输出到检查点同目录 policy_10000.onnx
python scripts/dog_27/export_posture_onnx.py /path/to/model_10000.pt

# 指定输出路径
python scripts/dog_27/export_posture_onnx.py /path/to/model_10000.pt -o /path/to/policy.onnx

# 用导出的 ONNX 打开演示 GUI
python sim2sim/dog27/posture_sim2sim.py --policy /path/to/policy_10000.onnx
```

本机可用解释器为 `/home/uwvwko/桌面/mjlab/.venv/bin/python`，服务器为 `/root/envs/mjlab16/bin/python`。默认使用 `cuda:0`（可通过 `--device` 指定）。导出会创建一个环境获取真实网络维度与元数据，无需打开 GUI。


平地跑跳任务使用 `export_jump_onnx.py`（275 维、独立 contract），不是姿态导出脚本。训练、评估和 GUI 用法见 `src/tasks/jump/README.md`。

侧空翻任务的训练命令、指标和浏览器回放见 [Dog27 侧空翻训练](README_side_flip.md)。
