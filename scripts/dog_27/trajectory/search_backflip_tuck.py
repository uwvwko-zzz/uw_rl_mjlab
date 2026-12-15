"""Run from the project root with python -m scripts.dog_27.trajectory.search_backflip_tuck."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from itertools import combinations, product

import mujoco as mj
import numpy as np
from scipy.optimize import differential_evolution

from src.assets.robots.dog27.dog27_constants import DOG27_LEG_JOINT_NAMES, get_spec
from src.assets.robots.dog27.pose import DEFAULT_ANGLES


class TuckSearch:
    def __init__(self):
        spec = get_spec()
        for geom in spec.geoms:
            if geom.contype:
                geom.conaffinity = 1
        m = self.model = spec.compile()
        self.data = mj.MjData(m)
        self.joints = [m.joint(n).id for n in DOG27_LEG_JOINT_NAMES]
        limits = m.jnt_range[self.joints]
        margin = .05 * np.ptp(limits, axis=1)
        self.lo = np.maximum(limits[:, 0] + margin, np.array(DEFAULT_ANGLES) - 1.2)
        self.hi = np.minimum(limits[:, 1] - margin, np.array(DEFAULT_ANGLES) + 1.2)
        # Same-body and direct parent/child shapes are filtered by MuJoCo.
        def eligible(i, j):
            a, b = m.geom_bodyid[[i, j]]
            return a != b and a != m.body_parentid[b] and b != m.body_parentid[a]
        self.ids = np.flatnonzero(m.geom_contype)
        self.pairs = np.array([(i, j) for i, j in combinations(self.ids, 2) if eligible(i, j)])
        self.bounds = m.geom_rbound[self.pairs].sum(1)

    def evaluate(self, pose, full=False):
        m, d = self.model, self.data
        d.qpos[m.jnt_qposadr[self.joints]] = pose
        mj.mj_fwdPosition(m, d)
        center = d.subtree_com[m.body('base_link').id]
        lever = d.xipos - center
        inertia = (m.body_inertia * d.ximat.reshape(-1, 3, 3)[:, 1]**2).sum()
        inertia += m.body_mass @ (lever[:, 0]**2 + lever[:, 2]**2)
        pairs = self.pairs
        if not full:
            offsets = d.geom_xpos[pairs[:, 0]] - d.geom_xpos[pairs[:, 1]]
            pairs = pairs[np.linalg.norm(offsets, axis=1) < self.bounds + .03]
        gap = min((mj.mj_geomDistance(m, d, i, j, .12, None) for i, j in pairs), default=.03)
        # Conservative swept radius in the sagittal plane, around the COM.
        radius = (np.linalg.norm((d.geom_xpos[self.ids] - center)[:, [0, 2]], axis=1)
                  + m.geom_rbound[self.ids]).max()
        return inertia, gap, radius


def symmetric(x):
    return np.r_[x[:3], -x[:3], x[3:], -x[3:]]


def path_gap(search, start, end, samples):
    """Use a detection margin on this offline model only."""
    m, d = search.model, search.data
    m.geom_margin[search.ids] = .02
    minimum = .02
    for pose in np.linspace(start, end, samples):
        d.qpos[m.jnt_qposadr[search.joints]] = pose
        mj.mj_fwdPosition(m, d)
        minimum = min(minimum, min((c.dist for c in d.contact), default=.02))
    return minimum


def main():
    search = TuckSearch()

    def objective(x):
        inertia, gap, radius = search.evaluate(symmetric(x))
        return inertia + .3 * radius + .06 * (x[0]**2 + x[3]**2) + 200 * max(.014 - gap, 0.)

    idx = [0, 1, 2, 6, 7, 8]
    result = differential_evolution(objective, list(zip(search.lo[idx], search.hi[idx])),
                                    seed=42, maxiter=100, popsize=10, tol=.0001)
    pose = symmetric(result.x.round(5))
    inertia, gap, radius = search.evaluate(pose, full=True)
    assert np.all((pose >= search.lo) & (pose <= search.hi))
    assert gap >= .0139 and search.data.ncon == 0
    print('FR FL RR RL', pose.tolist())
    print('pitch inertia, clearance, radius', inertia, gap, radius)
    start = symmetric(np.array([.15, .5, -.25, .05, -.45, .2]))
    best = -np.inf
    for r, h, t, u in product([-.36, -.18, 0, .18, .36], [.32, .46],
                              [.55, .9, 1.2], [-.3, -.7, -1, -1.25]):
        via = symmetric(np.array([h, t, -.65, r, u, .55]))
        score = min(path_gap(search, start, via, 18), path_gap(search, via, pose, 18))
        if score > best:
            best, waypoint = score, via
    clearance = min(path_gap(search, start, waypoint, 101), path_gap(search, waypoint, pose, 101))
    assert clearance > .01
    print('waypoint and sampled minimum clearance', waypoint, clearance)


if __name__ == '__main__':
    main()
