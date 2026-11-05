"""Deterministic combined challenge course for TPOUT GUI validation."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np
from runtime_control import MapSpec

# Traverse along +X from the flat spawn area. Distances are in metres.
SECTIONS = (
    (3, 9, "20 cm stairs, 30 cm treads"),
    (11, 18, "25 degree ascent and descent"),
    (20, 26, "15 degree cross slope"),
    (28, 35, "rough ground, 10 cm peak-to-trough"),
    (37, 43, "waves, 20 cm peak-to-trough"),
    (45, 52, "staggered stepping stones"),
    (54, 59, "15/20 cm obstacles"),
    (60, 60.4, "40 cm gap"),
)


def all_terrain_map(path: Path) -> MapSpec:
    """Build one continuous map containing multiple hard terrain sections."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-3, 65, 1361)
    y = np.linspace(-4, 4, 161)
    xx, yy = np.meshgrid(x, y)
    height = np.zeros_like(xx)

    # Eight 20 cm steps up, a landing, then eight steps down.
    up = (xx >= 3) & (xx < 5.4)
    height[up] = .2 * np.minimum(8, 1 + np.floor((xx[up] - 3 + 1e-8) / .3))
    height[(xx >= 5.4) & (xx < 6.6)] = 1.6
    down = (xx >= 6.6) & (xx < 9)
    height[down] = .2 * np.maximum(0, 7 - np.floor((xx[down] - 6.6 + 1e-8) / .3))

    slope = math.tan(math.radians(25))
    mask = (xx >= 11) & (xx < 14)
    height[mask] = (xx[mask] - 11) * slope
    height[(xx >= 14) & (xx < 15)] = 3 * slope
    mask = (xx >= 15) & (xx < 18)
    height[mask] = (18 - xx[mask]) * slope

    # Smooth entrance/exit to the transverse slope; centre line stays at z=0.
    mask = (xx >= 20) & (xx < 26)
    blend = np.clip(np.minimum(xx - 20, 26 - xx), 0, 1)
    height[mask] = (yy * math.tan(math.radians(15)) * blend)[mask]

    # Independent 10 cm-spaced random height samples, interpolated to 5 cm.
    rng = np.random.default_rng(20261014)
    coarse = rng.uniform(-.05, .05, (81, 71))
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((np.linspace(-4,4,81), np.linspace(28,35,71)), coarse)
    mask = (xx >= 28) & (xx <= 35)
    fade = np.clip(np.minimum(xx[mask]-28, 35-xx[mask]) / .5, 0, 1)
    height[mask] = interp(np.column_stack((yy[mask], xx[mask]))) * fade

    mask = (xx >= 37) & (xx <= 43)
    phase = 2 * np.pi * 4 * (xx[mask] - 37) / 6
    fade = np.clip(np.minimum(xx[mask]-37, 43-xx[mask]) / .5, 0, 1)
    height[mask] = .1 * np.sin(phase) * fade
    height[(xx >= 45) & (xx <= 52)] = -.15
    height[(xx >= 60) & (xx < 60.4)] = -.25

    z_min, z_max = float(height.min()), float(height.max())
    elevation = (height-z_min)/(z_max-z_min)
    root = ET.Element("mujoco", model="tpout_all_terrain")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "hfield", name="challenge_surface", nrow=str(len(y)), ncol=str(len(x)),
                  size=f"34 4 {z_max-z_min:.9f} .1",
                  elevation=" ".join(f"{v:.6f}" for v in elevation.ravel()))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="challenge_ground", type="hfield", hfield="challenge_surface",
                  pos=f"31 0 {z_min:.9f}", rgba=".3 .4 .45 1", friction=".8 .02 .001", condim="3")

    def box(name, pos, size, color):
        ET.SubElement(world, "geom", name=name, type="box", pos=" ".join(map(str,pos)),
                      size=" ".join(map(str,size)), rgba=color, friction=".8 .02 .001", condim="3")

    for i in range(10):
        # Top surfaces at ground reference z=0.12, with 15 cm longitudinal gaps.
        box(f"stone_{i}", (45.45+i*.65, (-1 if i%2 else 1)*.2, -.015),
            (.25,.5,.135), ".55 .6 .65 1")
    for i, h in enumerate((.15,.2,.15,.2)):
        box(f"obstacle_{i}", (54.5+i*1.2,0,h/2), (.06,1.3,h/2), ".7 .45 .2 1")
    # Visual start-of-section markers outside the central driving corridor.
    for i,(start,_,_) in enumerate(SECTIONS):
        box(f"marker_{i}", (start,-3.8,.15), (.08,.08,.15), ".9 .65 .15 1")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return MapSpec(path, contact_params={"condim":"3"})
