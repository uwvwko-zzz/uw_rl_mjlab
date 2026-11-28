# Dog27 后空翻参考轨迹

`go2_quad_backflip_50hz.txt` 是 go2_flip_TO 仓库公开的 Go2 轨迹优化结果。原始文件含 125 帧，采样间隔 20 ms。仓库的 BSD 2-Clause 声明随数据保存。

- [源文件](https://github.com/yusongmin1/go2_flip_TO/blob/main/datasets/go2/mocap_motions_go2/quad_backflip_50hz.txt)
- [源数据格式](https://github.com/yusongmin1/go2_flip_TO#go2-agile-dataset-format)

`dog27_go2w_backflip.npz` 供 `dog27_go2w_mimic_backflip` 使用。保留原始采样率，按 Dog27 的关节轴和顺序重映射角度，将越界角度裁到任务关节范围，按轮子碰撞几何修正根高度，再由 Dog27 正运动学重算轮心位置和速度。数据包含根位置、wxyz 四元数、根线速度和角速度、12 条腿关节角及速度、4 个机身系轮心位置以及回放用完整 qpos。

`scripts/dog_27/prepare_backflip_reference.py` 可重新生成数据并导出几何回放。轨迹需要在动力学环境内通过策略跟踪验证。
