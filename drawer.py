"""HO4 - Drawing robot: core planning, kinematics and robot control.

A marker is strapped to the lower leg of the 3-DOF reacher arm. This module
plans strokes (shapes, or anything drawn in the GUI) on the paper, solves
inverse kinematics for the *pen tip*, and drives the arm, using the joint
encoders to correct gravity sag and keep the pen on the paper.

Backends:
    dryrun  - no hardware; saves a PNG of the planned pen trace
    robot   - the real Dynamixel XL-320 arm (also logs commanded vs measured)

Setup on the robot (once per paper placement):
    python drawer.py --backend robot --calibrate    # touch the paper 6+ times
    python drawer.py --backend robot --set_center   # arm straight ahead = forward
    python drawer.py --backend robot --read         # print joint angles (zero checks)

Drawing:
    python drawer.py --backend robot --shape square --size 0.05
    python drawer.py --backend robot --shape all --size 0.035
    python drawer.py --backend dryrun --shape circle  # no robot needed
    python gui_server.py                              # touchpad GUI (see README)

Frames
------
* Base frame: the HO3 FK frame (z up, arm points straight up at q = 0).
* Foot frame: the frame returned by forward_kinematics.fk_foot(). At q = 0 it is
  aligned with the base frame, so PEN_OFFSET_FOOT was measured with the arm at
  all-zero joint angles: (pen tip) - (foot tip), along base x / y / z.
* Paper frame: origin (drawing centre), u (away from the base, along the leg),
  v (sideways) and normal n (up). Fitted by --calibrate, re-centred by
  --set_center. Strokes are given in (u, v) metres.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from reacher import forward_kinematics  # noqa: E402  (our HO3 FK)
from reacher import inverse_kinematics as ho3_ik  # noqa: E402  (HO3 IK constants)

# ---------------------------------------------------------------------------
# Configuration (measured / tuned on our robot - see README "Tuning log")
# ---------------------------------------------------------------------------

# Pen tip relative to the foot tip, expressed in the foot frame (metres).
# Measured with the arm at q = [0, 0, 0] (pointing straight up), along base
# x (the direction the arm bends toward the paper), y (motor axis), z (up the leg):
#   x = 6.5 cm  (side of the leg that faces the paper when drawing)
#   y = 0.25 cm (sideways; sign uncertain, only shifts drawings ~2 mm)
#   z = 2.5 cm  (past the foot ball, along the leg)
# A least-squares fit of the 13 calibration touches gave x = 6.8, z = 1.9 cm,
# consistent with these within its uncertainty.
# Accuracy: +-1 cm here changes the real pen-down depth by only ~1 mm, because
# --calibrate touches the paper using this same offset (errors mostly cancel).
# Wrong SIGN on x is not OK - calibration will warn (touch heights disagree).
PEN_OFFSET_FOOT = np.array([0.065, 0.0025, 0.025])

# Paper height in the model frame (origin = shoulder pivot). Calibration on
# 2026-12-02 measured -10.0 cm (13 touches, 2.3 mm spread). Only used for the
# dryrun default and as a sanity check - calibration measures the real plane.
EXPECTED_PAPER_Z = -0.100

CALIBRATION_FILE = os.path.join(HERE, "paper_calibration.json")

# Motion parameters (metres, metres/second)
HOVER_HEIGHT = 0.015      # pen-up height above the paper
PRESS_DEPTH = 0.0015      # how far "into" the paper the pen-down target is. Deeper presses
                          # made the pen catch on the paper (stick-slip, jagged edges).
DRAW_SPEED = 0.015        # pen-down speed along the stroke
TRAVEL_SPEED = 0.03       # pen-up moves between strokes
PLUNGE_SPEED = 0.008      # vertical moves (touch-down / lift-off)
CONTROL_DT = 0.03         # seconds per command (robot bus round trip is ~20-30 ms)

# Servo settings found by testing (2026-12-02). Factory gains (P32 I0 D0) sagged
# 5-9 deg at the shoulder; these bring the mean error under 0.5 deg.
# I = 0: an integral term (servo I gain or our feedback) pushes harder and harder
# when the pen catches on the paper, then the joint snaps (saw 19 deg hip jumps).
# Gravity sag is instead learned in the air by the feedback below and frozen.
ROBOT_GAINS = (64, 0, 8)      # XL-320 raw P, I, D
ROBOT_FEEDBACK = 0.05         # sag-learning gain, only active with the pen in the air
FEEDBACK_MIN_HEIGHT = 0.003   # learn only while pen is > 3 mm above the paper
# While drawing: if the encoders say the pen is ABOVE the paper (servo deadband
# left a joint short), nudge it down. Never pushes once at/below the surface,
# and the nudge fades there, so it can't wind up against the paper.
CONTACT_GAIN = 0.15
CONTACT_DECAY = 0.97          # per step, while touching
CONTACT_MAX = math.radians(3)
ROBOT_TORQUE_LIMIT = 40       # % - holding the arm needs ~20%; caps pen pressure
# After drawing, hold with I = 0: with I > 0 the servos hunt back and forth
# around their 0.29 deg steps while standing still.
ROBOT_HOLD_GAINS = (64, 0, 8)

# Encoder zero corrections (deg) added to what the motors report:
#   true joint angle = encoder angle + JOINT_OFFSET_DEG
# Measure with:  python drawer.py --backend robot --read
# 2026-12-02: with both legs on a straightedge the elbow read -1.3..-2.5 deg.
JOINT_OFFSET_DEG = np.array([0.0, 0.0, 2.0])

# Rotate every shape by this much (deg, counter-clockwise seen from above) so
# its sides line up with the paper edges instead of the robot's radial line.
SHAPE_ANGLE_DEG = 0.0    # shapes line up with the leg's forward direction (see --set_center)

# Empirical scale correction along the robot's own paper axes (u = away from
# the base, v = sideways), for distortion the kinematic model doesn't capture
# (pen tilting in its rubber-band mount, small link errors). From a 5 cm test
# square that measured 55 mm (u) x 45 mm (v); after the elbow offset the model
# accounts for 51.1 x 48.9, so the remaining factors are 1.076 and 0.921.
# Re-measure a 5 cm square and update: new = old * 50 / measured.
SHAPE_SCALE_UV = (1 / 1.076, 1 / 0.921)

# IK parameters - same Newton / finite-difference Jacobian method as HO3, but a
# tighter tolerance (HO3 used 1 cm, which is far too coarse for drawing).
IK_TOLERANCE = 0.0001       # converge to 0.1 mm
IK_ACCEPT = 0.0005          # reject a waypoint if still > 0.5 mm off
IK_MAX_ITERS = 100
IK_MAX_STEP = 0.2         # rad, clamp per Newton step for stability
IK_DAMPING = 1e-4         # damped least squares, avoids blow-ups near singularities
MAX_JOINT_JUMP = 0.25     # rad between consecutive waypoints -> treat as branch flip
JOINT_LIMIT = math.radians(150)  # XL-320 range is +-150 deg

# Default paper plane used when there is no calibration file (dryrun).
DEFAULT_PAPER = {
    "origin": [0.15, -ho3_ik.HIP_OFFSET, EXPECTED_PAPER_Z],
    "u": [1.0, 0.0, 0.0],
    "v": [0.0, 1.0, 0.0],
    "n": [0.0, 0.0, 1.0],
}


# ---------------------------------------------------------------------------
# Kinematics for the pen tip
# ---------------------------------------------------------------------------

def fk_pen(joint_angles, pen_offset=None):
    """Pen tip position (3,) in the base frame."""
    if pen_offset is None:
        pen_offset = PEN_OFFSET_FOOT
    T_foot = forward_kinematics.fk_foot(joint_angles)
    return (T_foot @ np.append(pen_offset, 1.0))[:3]


def jacobian_fd(fk_fn, joint_angles, delta=ho3_ik.PERTURBATION):
    """Finite-difference Jacobian (same approach as HO3, for any FK function)."""
    q = np.asarray(joint_angles, dtype=float)
    p0 = fk_fn(q)
    J = np.zeros((3, 3))
    for i in range(3):
        dq = q.copy()
        dq[i] += delta
        J[:, i] = (fk_fn(dq) - p0) / delta
    return J


def ik_pen(target, guess, pen_offset=None):
    """Newton-Raphson IK for the pen tip. Returns (q, error_m)."""
    fk_fn = lambda q: fk_pen(q, pen_offset)
    q = np.array(guess, dtype=float)
    err = np.inf
    for _ in range(IK_MAX_ITERS):
        residual = target - fk_fn(q)
        err = np.linalg.norm(residual)
        if err < IK_TOLERANCE:
            break
        J = jacobian_fd(fk_fn, q)
        # damped least squares: (J^T J + lambda I)^-1 J^T r
        step = np.linalg.solve(J.T @ J + IK_DAMPING * np.eye(3), J.T @ residual)
        norm = np.linalg.norm(step)
        if norm > IK_MAX_STEP:
            step *= IK_MAX_STEP / norm
        q = q + step
    err = np.linalg.norm(target - fk_fn(q))
    return np.arctan2(np.sin(q), np.cos(q)), err


# ---------------------------------------------------------------------------
# Paper frame
# ---------------------------------------------------------------------------

class Paper:
    def __init__(self, origin, u, v, n):
        self.origin = np.asarray(origin, dtype=float)
        self.u = np.asarray(u, dtype=float)
        self.v = np.asarray(v, dtype=float)
        self.n = np.asarray(n, dtype=float)

    def to_world(self, uv, height=0.0):
        """(u, v) on the paper + height along the normal -> base-frame xyz."""
        return self.origin + uv[0] * self.u + uv[1] * self.v + height * self.n

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("origin", "u", "v", "n")}

    @classmethod
    def load(cls, path=CALIBRATION_FILE):
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            print(f"Loaded paper calibration from {path}")
        else:
            print("No paper calibration found, using DEFAULT_PAPER")
            d = DEFAULT_PAPER
        return cls(d["origin"], d["u"], d["v"], d["n"])


# ---------------------------------------------------------------------------
# Shapes (in paper uv coordinates, metres). Each shape is a list of strokes;
# each stroke is an (N, 2) array drawn with the pen down.
# ---------------------------------------------------------------------------

def circle(center=(0.0, 0.0), diameter=0.04, segments=120):
    t = np.linspace(0, 2 * np.pi, segments + 1)
    r = diameter / 2
    return [np.stack([center[0] + r * np.cos(t), center[1] + r * np.sin(t)], axis=1)]


def regular_polygon(sides, center=(0.0, 0.0), size=0.04, rotation=0.0):
    """size = side length."""
    R = size / (2 * math.sin(math.pi / sides))  # circumradius
    t = rotation + np.arange(sides + 1) * 2 * np.pi / sides
    return [np.stack([center[0] + R * np.cos(t), center[1] + R * np.sin(t)], axis=1)]


def triangle(center=(0.0, 0.0), size=0.04):
    return regular_polygon(3, center, size, rotation=np.pi / 2)


def square(center=(0.0, 0.0), size=0.04):
    return regular_polygon(4, center, size, rotation=np.pi / 4)


SHAPES = {"circle": circle, "triangle": triangle, "square": square}


def rotate_strokes(strokes, angle_deg, center=(0.0, 0.0)):
    a = math.radians(angle_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.asarray(center)
    return [(np.asarray(st) - c) @ R.T + c for st in strokes]


def shape_strokes(name, center, size):
    if name == "all":
        gap = size * 1.5
        strokes = []
        for i, s in enumerate(["triangle", "circle", "square"]):
            c = (center[0], center[1] + (i - 1) * gap)
            strokes += SHAPES[s](c, size)
        return strokes
    return SHAPES[name](center, size)


# ---------------------------------------------------------------------------
# Planning: strokes -> timed Cartesian waypoints -> joint trajectory
# ---------------------------------------------------------------------------

def _segment(a, b, speed, dt):
    dist = np.linalg.norm(b - a)
    n = max(1, int(math.ceil(dist / (speed * dt))))
    return [a + (b - a) * (i / n) for i in range(1, n + 1)]


def plan_cartesian(strokes, paper, start_xyz=None, hover=HOVER_HEIGHT,
                   press=PRESS_DEPTH, dt=CONTROL_DT):
    """Returns (points (N,3), pen_down (N,) bool)."""
    pts, down = [], []

    def add(a, b, speed, is_down):
        seg = _segment(a, b, speed, dt)
        pts.extend(seg)
        down.extend([is_down] * len(seg))

    first_hover = paper.to_world(strokes[0][0], hover)
    cur = first_hover if start_xyz is None else np.asarray(start_xyz, dtype=float)
    if start_xyz is None:
        pts.append(cur)
        down.append(False)

    for stroke in strokes:
        above = paper.to_world(stroke[0], hover)
        add(cur, above, TRAVEL_SPEED, False)                 # travel pen-up
        touch = paper.to_world(stroke[0], -press)
        add(above, touch, PLUNGE_SPEED, False)               # lower gently
        cur = touch
        for uv in stroke[1:]:                                # draw
            nxt = paper.to_world(uv, -press)
            add(cur, nxt, DRAW_SPEED, True)
            cur = nxt
        lift = paper.to_world(stroke[-1], hover)
        add(cur, lift, PLUNGE_SPEED, False)                  # lift
        cur = lift
    return np.array(pts), np.array(down)


# Seeds for the first IK solve. Picks the solution closest to `reference`.
IK_SEEDS = [
    np.array([0.0, 0.6, 1.2]),
    np.array([0.0, 1.0, 1.0]),
    np.array([0.0, -0.6, -1.2]),
    np.array([0.0, 0.3, 2.0]),
    np.array([0.0, 1.4, 0.4]),
]


def solve_trajectory(points, reference=None, pen_offset=None):
    """IK for every waypoint, warm-started from the previous one.

    Raises RuntimeError if any point is unreachable, outside joint limits, or
    would make the arm flip elbow configuration mid-drawing. Nothing is sent to
    the robot unless the *whole* trajectory solves.
    """
    reference = np.zeros(3) if reference is None else np.asarray(reference)
    best = None
    for seed in [reference] + IK_SEEDS:
        q, err = ik_pen(points[0], seed, pen_offset)
        if err < IK_ACCEPT and np.all(np.abs(q) < JOINT_LIMIT):
            if best is None or np.linalg.norm(q - reference) < np.linalg.norm(best - reference):
                best = q
    if best is None:
        raise RuntimeError(f"First waypoint {points[0]} is unreachable")

    qs = [best]
    for i, p in enumerate(points[1:], start=1):
        q, err = ik_pen(p, qs[-1], pen_offset)
        if err > IK_ACCEPT:
            raise RuntimeError(f"Waypoint {i} {np.round(p, 4)} unreachable (err {err*1000:.1f} mm)")
        if np.any(np.abs(q) > JOINT_LIMIT):
            raise RuntimeError(f"Waypoint {i} needs joints {np.round(q, 2)} beyond limits")
        jump = np.max(np.abs(np.arctan2(np.sin(q - qs[-1]), np.cos(q - qs[-1]))))
        if jump > MAX_JOINT_JUMP:
            raise RuntimeError(f"Waypoint {i}: joint jump {jump:.2f} rad (IK branch flip)")
        qs.append(q)
    return np.array(qs)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def plot_trace(paper, cmd_pts, down, meas_pts=None, out_png=None):
    """Plot the pen path on the paper and the pen height, commanded vs measured."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return

    def to_paper(pts):
        rel = pts - paper.origin
        return rel @ paper.u * 1000, rel @ paper.v * 1000, rel @ paper.n * 1000

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    cu, cv, ch = to_paper(cmd_pts)
    ax1.plot(cv[~down], cu[~down], ".", ms=1, color="0.75", label="commanded, pen up")
    ax1.plot(np.where(down, cv, np.nan), np.where(down, cu, np.nan), "-", color="tab:green",
             lw=2, label="commanded, pen down")
    ax2.plot(ch, color="tab:green", label="commanded")
    if meas_pts is not None:
        mu, mv, mh = to_paper(meas_pts)
        ax1.plot(np.where(down, mv, np.nan), np.where(down, mu, np.nan), "-", color="tab:red",
                 lw=1, label="measured (encoders)")
        ax2.plot(mh, color="tab:red", label="measured (encoders)")
    ax1.set_aspect("equal"); ax1.set_xlabel("v [mm]"); ax1.set_ylabel("u [mm]")
    ax1.set_title("Pen path on paper"); ax1.legend(fontsize=8)
    ax2.axhline(0, color="k", lw=0.5); ax2.set_xlabel("step"); ax2.set_ylabel("pen height above paper [mm]")
    ax2.set_title("Pen height"); ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    print(f"Saved trace plot to {out_png}")


class DryRunBackend:
    def __init__(self, out_png=os.path.join(HERE, "dryrun_trace.png")):
        self.q = np.array(IK_SEEDS[0])
        self.log = []
        self.out_png = out_png

    def get_joints(self):
        return self.q.copy()

    def set_joints(self, q, pen_down=False):
        self.q = np.array(q)
        self.log.append((fk_pen(q), pen_down))

    def wait(self, dt):
        pass

    def close(self, paper=None):
        pts = np.array([p for p, _ in self.log])
        down = np.array([d for _, d in self.log])
        plot_trace(paper, pts, down, out_png=self.out_png)


class RobotBackend:
    """Real arm. Joint 1 (shoulder) sign is flipped on hardware, as in HO3.

    Every command also reads the encoders back, so we can log commanded vs
    actual joints. With feedback_gain > 0 the reading is used to correct the
    command: an integral term that learns the steady error (gravity sag) and
    adds it to the next command, clamped to FEEDBACK_MAX. It only learns while
    the pen is clearly in the air; on the paper the correction is frozen, since
    integrating against paper friction winds up and makes the joints snap.
    """

    FEEDBACK_MAX = math.radians(8)

    def __init__(self, gains=None, feedback_gain=0.0, torque_limit=None,
                 log_png=os.path.join(HERE, "robot_trace.png")):
        from reacher.dynamixel_interface import Reacher
        # The first scan after the port is reopened sometimes misses a motor; retry.
        for attempt in range(3):
            try:
                self.r = Reacher()
                break
            except RuntimeError as e:
                if attempt == 2:
                    raise
                print(f"  scan incomplete ({e.args[0].split(';')[1].strip()}), retrying...")
                time.sleep(0.5)
        time.sleep(0.25)
        ids = self.r.motor_IDs
        # pypot's get/set_pid_gain use (P, I, D) in its own units:
        # P = raw/8, I = raw/2.048, D = raw/250 (raw = XL-320 register value 0-254)
        to_raw = lambda g: (round(g[0] * 8), round(g[1] * 2.048), round(g[2] * 250))
        print("Servo gains (raw P, I, D):", [to_raw(g) for g in self.r.dxl_io.get_pid_gain(ids)])
        if gains is not None:
            self.set_gains(gains)
            print("  set to             :", [to_raw(g) for g in self.r.dxl_io.get_pid_gain(ids)])
        self.torque_limit = torque_limit
        if torque_limit is not None:
            # Caps how hard the arm can push - the I gain otherwise keeps winding up
            # against the paper. Holding the arm up needs ~20%.
            self.r.dxl_io.set_torque_limit({mid: torque_limit for mid in ids})
            time.sleep(0.05)
            print("Torque limit (%):", self.r.dxl_io.get_torque_limit(ids))
        self.feedback_gain = feedback_gain
        self.bias = np.zeros(3)      # gravity sag, learned in the air
        self.contact = np.zeros(3)   # one-sided "reach the paper" nudge while drawing
        self.q_meas = None
        self.log = []          # (q_desired, q_sent, q_measured, pen_down)
        self.paper = None      # set by draw_strokes; needed to know when the pen is in the air
        self.log_png = log_png

    def set_gains(self, gains):
        p, i, d = gains
        self.r.dxl_io.set_pid_gain({mid: (p / 8.0, i / 2.048, d / 250.0) for mid in self.r.motor_IDs})
        time.sleep(0.05)

    @staticmethod
    def _flip(q):
        q = np.array(q, dtype=float)
        q[1] *= -1
        return q

    def get_joints(self):
        return self._flip(self.r.get_joint_positions()) + np.radians(JOINT_OFFSET_DEG)

    def set_joints(self, q, pen_down=False):
        q = np.asarray(q, dtype=float)
        in_air = False
        h_meas = None
        if self.paper is not None and self.q_meas is not None:
            h_cmd = (fk_pen(q) - self.paper.origin) @ self.paper.n
            h_meas = (fk_pen(self.q_meas) - self.paper.origin) @ self.paper.n
            in_air = not pen_down and min(h_cmd, h_meas) > FEEDBACK_MIN_HEIGHT
        if self.feedback_gain > 0 and in_air:
            err = q - self.q_meas  # positive = arm is short of the target
            self.bias = np.clip(self.bias + self.feedback_gain * err, -self.FEEDBACK_MAX, self.FEEDBACK_MAX)
        if self.feedback_gain > 0 and pen_down and h_meas is not None:
            if h_meas > 0.0005:   # pen lifted off: push toward the commanded (in-paper) pose
                self.contact = np.clip(self.contact + CONTACT_GAIN * (q - self.q_meas),
                                       -CONTACT_MAX, CONTACT_MAX)
            else:                 # touching: let the nudge fade, never add pressure
                self.contact *= CONTACT_DECAY
        elif not pen_down:
            self.contact *= CONTACT_DECAY
        q_sent = q + self.bias + self.contact
        self.r.set_joint_positions(self._flip(q_sent - np.radians(JOINT_OFFSET_DEG)))
        self.q_meas = self.get_joints()
        self.log.append((q, q_sent, self.q_meas, pen_down))

    def wait(self, dt):
        time.sleep(dt)

    # -- motor health (XL-320 control table, read directly) -----------------
    def _read_raw(self, mid, address, length):
        from pypot.dynamixel.protocol import v2
        sp = self.r.dxl_io._send_packet(v2.DxlReadDataPacket(mid, address, length), error_handler=None)
        return list(sp.parameters)

    def health(self):
        """Per motor: hardware error flags, torque on, temperature, voltage, load."""
        io, ids = self.r.dxl_io, self.r.motor_IDs
        temps, volts = io.get_present_temperature(ids), io.get_present_voltage(ids)
        loads = io.get_present_load(ids)
        out = []
        names = {1: "overload", 2: "overheating", 4: "input voltage"}
        for k, mid in enumerate(ids):
            err = self._read_raw(mid, 50, 1)[0]      # Hardware Error Status
            tq = self._read_raw(mid, 24, 1)[0]       # Torque Enable
            out.append({"id": mid, "name": ["hip", "shoulder", "elbow"][mid - 1],
                        "errors": [n for b, n in names.items() if err & b],
                        "torque": bool(tq), "temp_c": temps[k], "volt": round(volts[k], 1),
                        "load_pct": round(loads[k], 1)})
        return out

    def reboot(self):
        """Clear hardware errors (e.g. overload) without unplugging. Torque is OFF afterwards."""
        from pypot.dynamixel.protocol import v2
        for mid in self.r.motor_IDs:
            try:
                self.r.dxl_io._send_packet(v2.DxlInstructionPacket(mid, 0x08, ()), error_handler=None)
            except Exception:  # noqa: BLE001 - the motor may not answer while rebooting
                pass
        time.sleep(1.0)
        if self.torque_limit is not None:
            self.r.dxl_io.set_torque_limit({mid: self.torque_limit for mid in self.r.motor_IDs})
        self.set_gains(ROBOT_HOLD_GAINS)

    def torque(self, on):
        ids = self.r.motor_IDs
        if on:
            # Hold the current pose first so the servos don't snap to an old goal.
            present = self.r.dxl_io.get_present_position(ids)
            self.r.dxl_io.set_goal_position(dict(zip(ids, present)))
            self.r.dxl_io.enable_torque(ids)
        else:
            self.r.dxl_io.disable_torque(ids)

    def close(self, paper=None):
        self.set_gains(ROBOT_HOLD_GAINS)
        if not self.log or paper is None:
            return
        q_des = np.array([l[0] for l in self.log])
        q_sent = np.array([l[1] for l in self.log])
        q_meas = np.array([l[2] for l in self.log])
        down = np.array([l[3] for l in self.log])
        np.savez(self.log_png.replace(".png", ".npz"), q_des=q_des, q_sent=q_sent, q_meas=q_meas,
                 down=down, paper=np.array([paper.origin, paper.u, paper.v, paper.n]))
        cmd = np.array([fk_pen(q) for q in q_des])
        meas = np.array([fk_pen(q) for q in q_meas])
        sel = down if down.any() else np.ones(len(down), bool)
        err = np.degrees(q_des - q_meas)[sel]
        print("\nWhile drawing - tracking (desired - measured), degrees [hip, shoulder, elbow]:")
        print("  mean :", np.round(err.mean(0), 2), "  <- steady offset (sag) if not ~0")
        print("  max  :", np.round(np.abs(err).max(0), 2))
        dm = (meas - cmd)[sel]
        h_err = dm @ paper.n * 1000
        xy_err = np.linalg.norm(dm - np.outer(dm @ paper.n, paper.n), axis=1) * 1000
        print(f"Pen height error (measured - commanded): mean {h_err.mean():+.1f} mm, "
              f"range {h_err.min():+.1f}..{h_err.max():+.1f} mm")
        print(f"Pen in-plane error: mean {xy_err.mean():.1f} mm, max {xy_err.max():.1f} mm")
        if self.feedback_gain > 0:
            print("Final feedback correction (deg):", np.round(np.degrees(self.bias), 2))
        plot_trace(paper, cmd, down, meas, out_png=self.log_png)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

class DrawAborted(Exception):
    """Raised inside a motion when backend.abort is set (e.g. the GUI's Stop button)."""


def _check_abort(backend):
    if getattr(backend, "abort", False):
        raise DrawAborted()


def move_joints_smooth(backend, q_from, q_to, duration=2.0, dt=CONTROL_DT):
    """Joint-space cosine interpolation (used only to reach the first hover pose)."""
    n = max(1, int(duration / dt))
    for i in range(1, n + 1):
        _check_abort(backend)
        s = 0.5 - 0.5 * math.cos(math.pi * i / n)
        backend.set_joints(q_from + s * (q_to - q_from))
        backend.wait(dt)


def run_trajectory(backend, qs, pen_down, dt=CONTROL_DT):
    t_next = time.time()
    for q, d in zip(qs, pen_down):
        _check_abort(backend)
        backend.set_joints(q, d)
        t_next += dt
        remaining = t_next - time.time()
        if remaining > 0:
            backend.wait(remaining)


def plan_drawing(strokes, paper, q_now):
    """Plan + solve everything before moving. Raises RuntimeError if unreachable.

    Returns dict with joint trajectories (qs, down, qs_back, down_back), the
    Cartesian points (pts, pts_back) and the estimated duration in seconds.
    """
    pts, down = plan_cartesian(strokes, paper)
    qs = solve_trajectory(pts, reference=q_now)
    # Pen-up travel back to the hover point above the first stroke's start
    pts_back = np.array(_segment(pts[-1], paper.to_world(strokes[0][0], HOVER_HEIGHT),
                                 TRAVEL_SPEED, CONTROL_DT))
    down_back = np.zeros(len(pts_back), dtype=bool)
    qs_back = solve_trajectory(np.vstack([pts[-1:], pts_back]), reference=qs[-1])[1:]
    approach_steps = int(2.0 / CONTROL_DT)
    return dict(qs=qs, down=down, qs_back=qs_back, down_back=down_back, pts=pts,
                pts_back=pts_back, steps=approach_steps + len(qs) + len(qs_back),
                seconds=(approach_steps + len(qs) + len(qs_back)) * CONTROL_DT)


def execute_plan(backend, plan, q_now):
    move_joints_smooth(backend, q_now, plan["qs"][0])
    run_trajectory(backend, plan["qs"], plan["down"])
    run_trajectory(backend, plan["qs_back"], plan["down_back"])


def lift_pen(backend, paper, height=HOVER_HEIGHT):
    """Straight up off the paper from wherever the arm is (used after an abort)."""
    backend.abort = False
    q_now = backend.get_joints()
    p = fk_pen(q_now)
    above = p + (height - (p - paper.origin) @ paper.n) * paper.n
    pts = np.array(_segment(p, above, PLUNGE_SPEED * 2, CONTROL_DT))
    qs = solve_trajectory(np.vstack([p[None], pts]), reference=q_now)[1:]
    run_trajectory(backend, qs, np.zeros(len(qs), dtype=bool))


def park(backend, paper, height=0.03):
    """Pen up and over the drawing centre, `height` above the paper."""
    q_now = backend.get_joints()
    h = (fk_pen(q_now) - paper.origin) @ paper.n
    if h < 0.02:                      # near the paper: go straight up first
        lift_pen(backend, paper, height=max(0.02, h + 0.01))
        q_now = backend.get_joints()
    q_target, err = ik_pen(paper.to_world((0.0, 0.0), height), q_now)
    if err > IK_ACCEPT:
        raise RuntimeError("Park position unreachable")
    move_joints_smooth(backend, q_now, q_target, duration=1.5)


def draw_strokes(backend, strokes, paper, confirm=False):
    """Draw arbitrary strokes (list of (N,2) uv arrays). Shapes, the touchpad
    GUI and anything else all go through here."""
    q_now = backend.get_joints()
    if isinstance(backend, RobotBackend):
        backend.paper = paper
    plan = plan_drawing(strokes, paper, q_now)
    print(f"Planned {len(plan['qs'])} waypoints (~{plan['seconds']:.0f} s). All IK solutions verified.")
    if confirm:
        input("Press Enter to start drawing (Ctrl-C to abort)...")
    execute_plan(backend, plan, q_now)


def paper_from_touches(points):
    """Paper frame from touched pen positions (first = drawing centre).

    >= 6 touches: least-squares plane z = a + b x + c y (captures the small
    reach-dependent model error). Fewer: level plane at the mean height, since
    a tilt from few noisy touches is unreliable.
    """
    points = np.asarray(points)
    center = points[0]
    if len(points) >= 6:
        A = np.c_[np.ones(len(points)), points[:, 0], points[:, 1]]
        coef, *_ = np.linalg.lstsq(A, points[:, 2], rcond=None)
        resid = points[:, 2] - A @ coef
        n = np.array([-coef[1], -coef[2], 1.0])
        n /= np.linalg.norm(n)
        origin = np.array([center[0], center[1], coef @ [1, center[0], center[1]]])
        kind = "fitted plane"
    else:
        resid = points[:, 2] - points[:, 2].mean()
        n = np.array([0.0, 0.0, 1.0])
        origin = np.array([center[0], center[1], points[:, 2].mean()])
        kind = "level plane"
    radial = np.array([center[0], center[1], 0.0])
    u = radial - (radial @ n) * n          # away from the base, within the plane
    u /= np.linalg.norm(u)
    tilt = math.degrees(math.acos(n[2]))
    print(f"Paper ({kind}): height {origin[2] * 100:.2f} cm at centre, tilt {tilt:.1f} deg, "
          f"touch residual {np.sqrt(np.mean(resid ** 2)) * 1000:.1f} mm RMS")
    return Paper(origin, u, np.cross(n, u), n), resid


def read_joints(backend):
    """Torque off; print joint angles each time Enter is pressed (for zero checks)."""
    if not isinstance(backend, RobotBackend):
        sys.exit("--read needs --backend robot")
    input("Torque will turn OFF - support the arm, then press Enter...")
    backend.torque(False)
    print("Current JOINT_OFFSET_DEG:", JOINT_OFFSET_DEG)
    print("Elbow check: lay a straightedge along the upper AND lower leg so they're in one")
    print("straight line. The elbow should then read 0. If it reads E, set")
    print("JOINT_OFFSET_DEG[2] += -E.")
    try:
        while True:
            cmd = input("Enter = read, q = quit: ").strip().lower()
            if cmd == "q":
                break
            q = np.degrees(backend.get_joints())
            print(f"  hip {q[0]:7.1f}   shoulder {q[1]:7.1f}   elbow {q[2]:7.1f}   (deg, model convention)")
    finally:
        input("Hold the arm - torque coming back ON. Press Enter...")
        backend.torque(True)


def set_center(backend):
    """Re-centre the drawing area straight ahead of the leg, keeping the plane.

    You put the pen tip on the paper where shapes should be centred, with the
    arm pointing straight ahead. That hip angle becomes the forward direction:
    shapes are centred there and their near-far sides run along the leg.
    """
    if not isinstance(backend, RobotBackend):
        sys.exit("--set_center needs --backend robot")
    old = Paper.load()
    input("Torque will turn OFF - support the arm, then press Enter...")
    backend.torque(False)
    try:
        input("Point the arm STRAIGHT AHEAD and rest the pen tip lightly on the paper where\n"
              "shapes should be centred, then press Enter...")
        q = backend.get_joints()
    finally:
        input("Hold the arm - torque coming back ON. Press Enter...")
        backend.torque(True)
    p = fk_pen(q)
    n = old.n
    origin = p - ((p - old.origin) @ n) * n          # drop onto the fitted plane
    fwd = np.array([math.cos(q[0]), math.sin(q[0]), 0.0])
    u = fwd - (fwd @ n) * n
    u /= np.linalg.norm(u)
    paper = Paper(origin, u, np.cross(n, u), n)
    print(f"Forward hip angle {math.degrees(q[0]):.1f} deg; centre moved "
          f"{np.linalg.norm(origin - old.origin) * 100:.1f} cm; pen was "
          f"{(p - old.origin) @ n * 1000:+.1f} mm from the fitted plane")
    with open(CALIBRATION_FILE) as f:
        data = json.load(f)
    data.update(paper.to_dict())
    data["forward_hip_deg"] = math.degrees(q[0])
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved to {CALIBRATION_FILE}")


def calibrate(backend):
    """Teach the paper by hand: torque off, touch the pen tip to the paper.

    The paper lies flat on the same table as the robot base, so the plane is
    assumed level (normal = base z). Fitting a tilted plane from 3 touches turned
    out to be fragile: ~0.3 deg of servo read noise can tilt it ~5 deg and put
    the pen +-3 mm off the paper. Instead we average the height of several
    touches, which makes noise shrink with every extra touch.

    First touch = centre of the drawing area. u points away from the base.
    """
    if not isinstance(backend, RobotBackend):
        sys.exit("Calibration needs --backend robot")
    print("Turning torque OFF. Support the arm with your hand.")
    input("Press Enter to continue...")
    backend.torque(False)

    input("Touch the pen tip LIGHTLY to the paper where shapes should be CENTRED, then Enter...")
    qj = backend.get_joints()
    center = fk_pen(qj)
    points = [center]
    joints = [qj]
    print(f"  centre {np.round(center * 100, 2)} cm")
    print("Now touch a few more spots around the drawing area (spread ~3-5 cm apart).")
    while True:
        cmd = input(f"[{len(points)} touches] Enter = record, d = done: ").strip().lower()
        if cmd == "d":
            if len(points) >= 4:
                break
            print("Touch at least 4 points in total.")
            continue
        qj = backend.get_joints()
        p = fk_pen(qj)
        points.append(p)
        joints.append(qj)
        print(f"  pen {np.round(p * 100, 2)} cm")

    input("Hold the arm in place - torque coming back ON. Press Enter...")
    backend.torque(True)

    points = np.array(points)
    paper, resid = paper_from_touches(points)
    if np.sqrt(np.mean(resid ** 2)) > 0.003:
        print("WARNING: touch heights scatter by >3 mm. Re-check the pen offset (and its sign) or "
              "redo the calibration pressing very lightly.")
    if abs(paper.origin[2] - EXPECTED_PAPER_Z) > 0.015:
        print("WARNING: height is >1.5 cm from the expected value - check the pen offset.")
    with open(CALIBRATION_FILE, "w") as f:
        json.dump({**paper.to_dict(), "touched_points": points.tolist(),
                   "touched_joints": np.array(joints).tolist(),
                   "joint_offset_deg": JOINT_OFFSET_DEG.tolist(),
                   "pen_offset_foot": PEN_OFFSET_FOOT.tolist()}, f, indent=2)
    print(f"Saved calibration to {CALIBRATION_FILE}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["dryrun", "robot"], default="dryrun")
    ap.add_argument("--shape", choices=list(SHAPES) + ["all"], default="square")
    ap.add_argument("--size", type=float, default=0.03, help="circle diameter / side length [m]")
    ap.add_argument("--center", type=float, nargs=2, default=[0.0, 0.0], metavar=("U", "V"),
                    help="shape centre in paper coordinates [m]")
    ap.add_argument("--calibrate", action="store_true", help="teach the paper plane (robot only)")
    ap.add_argument("--set_center", action="store_true",
                    help="place the pen straight ahead to set the drawing centre/forward direction")
    ap.add_argument("--read", action="store_true",
                    help="torque off and print joint angles on Enter (zero checks). Robot only")
    ap.add_argument("--angle", type=float, default=None,
                    help="rotate shapes by this many degrees CCW (default SHAPE_ANGLE_DEG)")
    ap.add_argument("--z_mm", type=float, default=0.0,
                    help="shift the paper plane up (+) / down (-) in mm. Use e.g. 20 for an "
                         "in-the-air rehearsal, or -1 to press a little harder")
    ap.add_argument("--gains", type=int, nargs=3, metavar=("P", "I", "D"),
                    help="XL-320 PID gains, raw register units 0-254 (default %s; factory 32 0 0). "
                         "Robot only; resets when motor power is cycled" % (ROBOT_GAINS,))
    ap.add_argument("--torque_limit", type=float, metavar="PCT",
                    help="cap servo torque in %%%% (default %d) so the pen can't press hard" % ROBOT_TORQUE_LIMIT)
    ap.add_argument("--feedback", type=float, default=ROBOT_FEEDBACK,
                    help="sag correction learned from the encoders while the pen is in the air "
                         "(default %(default)s, 0 = off)")
    args = ap.parse_args()

    if args.backend == "robot":
        backend = RobotBackend(gains=args.gains or ROBOT_GAINS, feedback_gain=args.feedback,
                               torque_limit=args.torque_limit or ROBOT_TORQUE_LIMIT)
    else:
        backend = DryRunBackend()

    setup_mode = {"read": read_joints, "set_center": set_center, "calibrate": calibrate}
    for name, fn in setup_mode.items():
        if getattr(args, name):
            try:
                fn(backend)
            finally:
                if isinstance(backend, RobotBackend):
                    backend.set_gains(ROBOT_HOLD_GAINS)  # stop hold hunting
            return

    paper = Paper.load()
    if args.z_mm:
        paper.origin = paper.origin + paper.n * args.z_mm / 1000.0
        print(f"Paper plane shifted {args.z_mm:+.1f} mm")

    strokes = shape_strokes(args.shape, args.center, args.size)
    angle = SHAPE_ANGLE_DEG if args.angle is None else args.angle
    if angle:
        strokes = rotate_strokes(strokes, angle, args.center)
    if args.backend == "robot":  # hardware-only correction, applied in robot (u, v) axes
        c = np.asarray(args.center)
        strokes = [(st - c) * np.asarray(SHAPE_SCALE_UV) + c for st in strokes]
    try:
        draw_strokes(backend, strokes, paper, confirm=(args.backend == "robot"))
    except RuntimeError as e:
        sys.exit(f"Planning failed, robot not moved: {e}")
    except KeyboardInterrupt:
        print("Aborted.")
    finally:
        backend.close(paper)


if __name__ == "__main__":
    main()
