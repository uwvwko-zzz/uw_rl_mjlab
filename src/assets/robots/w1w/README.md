# W1W robot assets

`parameters.py`: shared native joint names, control constants and asset paths.
`w1w_constants.py`: mjlab robot entity and actuator configuration.
`urdf/`, `xmls/`, `meshes/`: canonical robot assets for training and validation.

The W1W training tasks have been removed. Robot assets and standalone playback tools are retained.

Conversion and kinematic validation retain their commands:

```bash
python -m sim2sim.w1w_urdf1.convert_urdf
python -m sim2sim.w1w_urdf1.validate
```

Legacy `src.w1w_robot` and `sim2sim.w1w_urdf1.robot` imports forward to `parameters.py` for compatibility.
