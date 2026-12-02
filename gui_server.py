"""HO4 - touchpad drawing GUI for the reacher arm.

Draw on the laptop touchpad in the browser; the robot reproduces it on paper.
While it draws, the page overlays the commanded pen path and the pen position
measured by the joint encoders (forward kinematics of the real joint angles).

    python gui_server.py                    # real robot
    python gui_server.py --backend demo     # no robot, for trying the GUI

then open http://localhost:8350

Only standard-library HTTP; the page polls /api/state ~10x per second.
"""

import argparse
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drawer as d  # noqa: E402

PORT = 8350
CANVAS_HALF_MM = 40          # canvas covers +-40 mm around the drawing centre
GRID_STEP_MM = 2.0           # reachability map resolution
SIMPLIFY_MM = 0.4            # Ramer-Douglas-Peucker tolerance for touchpad strokes
MIN_STROKE_MM = 1.5          # ignore accidental taps shorter than this


# ---------------------------------------------------------------------------
# Demo backend: no hardware, real-time pacing, "measured" = commanded + noise
# ---------------------------------------------------------------------------

class DemoBackend:
    def __init__(self):
        self.q = np.radians([90.0, 55.0, 40.0])
        self.log = []
        self.abort = False
        self.rng = np.random.default_rng(0)

    def get_joints(self):
        return self.q.copy()

    def set_joints(self, q, pen_down=False):
        self.q = np.array(q, dtype=float)
        meas = self.q + np.radians(0.15) * self.rng.standard_normal(3)
        self.log.append((self.q.copy(), self.q.copy(), meas, pen_down))

    def wait(self, dt):
        time.sleep(dt)


# ---------------------------------------------------------------------------
# Stroke clean-up
# ---------------------------------------------------------------------------

def rdp(points, eps):
    """Ramer-Douglas-Peucker polyline simplification."""
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-12:
        dists = np.linalg.norm(points - a, axis=1)
    else:
        rel = points - a
        dists = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / L
    i = int(np.argmax(dists))
    if dists[i] > eps:
        left = rdp(points[: i + 1], eps)
        right = rdp(points[i:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def clean_strokes(strokes_mm):
    """mm uv strokes from the page -> simplified, ordered strokes in metres."""
    out = []
    for st in strokes_mm:
        st = np.asarray(st, dtype=float)
        if len(st) < 2 or np.linalg.norm(np.diff(st, axis=0), axis=1).sum() < MIN_STROKE_MM:
            continue
        out.append(rdp(st, SIMPLIFY_MM))
    # greedy nearest-neighbour ordering (and direction) to cut pen-up travel
    ordered, cur = [], np.zeros(2)
    while out:
        best = min(range(len(out)), key=lambda k: min(np.linalg.norm(out[k][0] - cur),
                                                      np.linalg.norm(out[k][-1] - cur)))
        st = out.pop(best)
        if np.linalg.norm(st[-1] - cur) < np.linalg.norm(st[0] - cur):
            st = st[::-1]
        ordered.append(st)
        cur = st[-1]
    return [st / 1000.0 for st in ordered]


# ---------------------------------------------------------------------------
# Robot controller (one drawing at a time, in a background thread)
# ---------------------------------------------------------------------------

class Controller:
    def __init__(self, backend_name):
        self.backend_name = backend_name
        self.paper = d.Paper.load()
        if backend_name == "robot":
            self.backend = d.RobotBackend(gains=d.ROBOT_HOLD_GAINS, feedback_gain=d.ROBOT_FEEDBACK,
                                          torque_limit=d.ROBOT_TORQUE_LIMIT)
            self.backend.abort = False
        else:
            self.backend = DemoBackend()
        self.lock = threading.Lock()
        self.status = "idle"          # idle | drawing | stopping | moving | error
        self.message = "Ready"
        self.job = 0
        self.plan_steps = 1
        self.log_start = 0
        self.reach = self._reachability()

    # -- workspace ---------------------------------------------------------
    def _reachability(self):
        """Which (u, v) cells can be drawn: IK at the paper and at hover height."""
        t0 = time.time()
        n = int(2 * CANVAS_HALF_MM / GRID_STEP_MM) + 1
        coords = np.linspace(-CANVAS_HALF_MM, CANVAS_HALF_MM, n)
        ok = np.zeros((n, n), dtype=bool)
        q_row = self.backend.get_joints()
        for i, u in enumerate(coords):
            q = q_row
            for j, v in enumerate(coords):
                uv = np.array([u, v]) / 1000.0
                good = True
                for h in (-d.PRESS_DEPTH, d.HOVER_HEIGHT):
                    qq, err = d.ik_pen(self.paper.to_world(uv, h), q)
                    if err > d.IK_ACCEPT or np.any(np.abs(qq) > d.JOINT_LIMIT):
                        good = False
                        break
                    q = qq
                ok[i, j] = good
                if j == 0 and good:
                    q_row = q
        print(f"Reachability map {n}x{n} computed in {time.time() - t0:.1f} s "
              f"({ok.mean() * 100:.0f}% of the canvas reachable)")
        return {"coords_mm": coords.tolist(), "ok": ok.astype(int).tolist()}

    def scale(self, strokes):
        if self.backend_name == "robot":
            return [st * np.asarray(d.SHAPE_SCALE_UV) for st in strokes]
        return strokes

    # -- planning ----------------------------------------------------------
    def plan(self, strokes_mm):
        strokes = clean_strokes(strokes_mm)
        if not strokes:
            raise RuntimeError("Nothing to draw - drag on the canvas first")
        plan = d.plan_drawing(self.scale(strokes), self.paper, self.backend.get_joints())
        return strokes, plan

    def preview(self, strokes_mm):
        strokes, plan = self.plan(strokes_mm)
        pts = np.vstack([plan["pts"], plan["pts_back"]])
        down = np.concatenate([plan["down"], plan["down_back"]])
        uv = self._to_uv(pts, unscale=True)
        return {"path": uv.tolist(), "down": down.astype(int).tolist(),
                "seconds": plan["seconds"], "strokes": len(strokes),
                "simplified_points": int(sum(len(s) for s in strokes))}

    def _to_uv(self, pts, unscale=False):
        rel = pts - self.paper.origin
        uv = np.c_[rel @ self.paper.u, rel @ self.paper.v] * 1000.0
        if unscale and self.backend_name == "robot":
            uv = uv / np.asarray(d.SHAPE_SCALE_UV)   # show it where the pen will really land
        return uv

    # -- drawing -----------------------------------------------------------
    def start(self, strokes_mm):
        with self.lock:
            self._busy_check()
            if isinstance(self.backend, d.RobotBackend):
                for m in self.backend.health():
                    if m["errors"]:
                        raise RuntimeError(f"{m['name'].title()} motor reports {', '.join(m['errors'])} "
                                           "- press Reset motors (support the arm)")
                    if not m["torque"]:
                        raise RuntimeError(f"{m['name'].title()} motor has torque off - press Hold")
            strokes, plan = self.plan(strokes_mm)
            self.job += 1
            self.status, self.message = "drawing", "Drawing..."
            self.plan_steps = plan["steps"]
            self.log_start = len(self.backend.log)
            self.backend.abort = False
        threading.Thread(target=self._run, args=(plan,), daemon=True).start()
        return {"job": self.job, "seconds": plan["seconds"]}

    def _run(self, plan):
        b = self.backend
        try:
            if isinstance(b, d.RobotBackend):
                b.paper = self.paper
                b.contact[:] = 0
                b.set_gains(d.ROBOT_GAINS)
            d.execute_plan(b, plan, b.get_joints())
            self.status, self.message = "idle", "Done"
        except d.DrawAborted:
            self.message = "Stopped - lifting pen"
            try:
                d.lift_pen(b, self.paper)
            except Exception as e:  # noqa: BLE001
                print("lift failed:", e)
            self.status, self.message = "idle", "Stopped"
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.status, self.message = "error", f"Error: {e}"
        finally:
            if isinstance(b, d.RobotBackend):
                b.set_gains(d.ROBOT_HOLD_GAINS)   # stop hold hunting

    # -- arm handling ------------------------------------------------------
    def _busy_check(self):
        if self.status in ("drawing", "stopping", "moving"):
            raise RuntimeError("Robot is busy")

    def _bg(self, label, fn):
        """Run a short robot action in the background with a status message."""
        with self.lock:
            self._busy_check()
            self.status, self.message = "moving", label
            self.log_start = len(self.backend.log)
            self.plan_steps = 60
        def run():
            try:
                fn()
                self.status, self.message = "idle", label.replace("...", "") + " - done"
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.status, self.message = "error", f"Error: {e}"
        threading.Thread(target=run, daemon=True).start()

    def park(self):
        b = self.backend
        def fn():
            if isinstance(b, d.RobotBackend):
                b.paper = self.paper
                b.set_gains(d.ROBOT_GAINS)
            try:
                d.park(b, self.paper)
            finally:
                if isinstance(b, d.RobotBackend):
                    b.set_gains(d.ROBOT_HOLD_GAINS)
        self._bg("Parking above the paper...", fn)

    def set_torque(self, on):
        self._busy_check()
        if isinstance(self.backend, d.RobotBackend):
            self.backend.torque(on)
        self.message = "Holding position" if on else "Arm released - move it by hand, then press Hold"

    def reset_motors(self):
        self._busy_check()
        if isinstance(self.backend, d.RobotBackend):
            self.backend.reboot()
        self.status, self.message = "idle", "Motors reset - arm is released, press Hold when ready"

    def health(self):
        if not isinstance(self.backend, d.RobotBackend):
            return {"motors": [{"id": i + 1, "name": n, "errors": [], "torque": True, "temp_c": 30,
                                "volt": 7.4, "load_pct": 0} for i, n in enumerate(["hip", "shoulder", "elbow"])]}
        if self.status in ("drawing", "stopping", "moving"):
            return {"busy": True}          # don't add bus traffic mid-motion
        with self.lock:
            return {"motors": self.backend.health()}

    def stop(self):
        if self.status == "drawing":
            self.status = "stopping"
            self.backend.abort = True

    def state(self, since):
        log = self.backend.log
        n = len(log)
        since = min(max(since, self.log_start), n)
        pts = []
        for q_des, _, q_meas, down in log[since:n]:
            c = d.fk_pen(q_des)
            m = d.fk_pen(q_meas)
            cuv = self._to_uv(c[None])[0]
            muv = self._to_uv(m[None])[0]
            if self.backend_name == "robot":
                cuv = cuv / np.asarray(d.SHAPE_SCALE_UV)
                muv = muv / np.asarray(d.SHAPE_SCALE_UV)
            h = (m - self.paper.origin) @ self.paper.n * 1000.0
            pts.append([round(cuv[0], 2), round(cuv[1], 2), round(muv[0], 2), round(muv[1], 2),
                        round(h, 2), int(down)])
        done = n - self.log_start
        extra = {}
        if isinstance(self.backend, d.RobotBackend):
            extra["sag_correction_deg"] = np.round(np.degrees(self.backend.bias), 2).tolist()
        return {"status": self.status, "message": self.message, "job": self.job,
                "next": n, "points": pts,
                "progress": min(1.0, done / max(1, self.plan_steps)) if self.status != "idle" else
                (1.0 if done else 0.0), **extra}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def make_handler(ctrl):
    def page():
        with open(os.path.join(HERE, "gui.html"), "rb") as fh:
            return fh.read()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = page()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/config":
                self._json({"backend": ctrl.backend_name, "half_mm": CANVAS_HALF_MM,
                            "reach": ctrl.reach, "draw_speed_mm_s": d.DRAW_SPEED * 1000})
            elif self.path == "/api/health":
                self._json(ctrl.health())
            elif self.path.startswith("/api/state"):
                since = int(self.path.split("since=")[-1]) if "since=" in self.path else 0
                self._json(ctrl.state(since))
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                data = self._body()
                if self.path == "/api/preview":
                    self._json(ctrl.preview(data["strokes"]))
                elif self.path == "/api/draw":
                    self._json(ctrl.start(data["strokes"]))
                elif self.path == "/api/stop":
                    ctrl.stop()
                    self._json({"ok": True})
                elif self.path == "/api/park":
                    ctrl.park()
                    self._json({"ok": True})
                elif self.path == "/api/torque":
                    ctrl.set_torque(bool(data.get("on")))
                    self._json({"ok": True})
                elif self.path == "/api/reset_motors":
                    ctrl.reset_motors()
                    self._json({"ok": True})
                else:
                    self.send_error(404)
            except RuntimeError as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["robot", "demo"], default="robot")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    ctrl = Controller(args.backend)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ctrl))
    print(f"\nDrawing GUI ({args.backend}) at http://localhost:{args.port}  (Ctrl-C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop()
        time.sleep(0.3)
        if isinstance(ctrl.backend, d.RobotBackend):
            ctrl.backend.set_gains(d.ROBOT_HOLD_GAINS)
        print("bye")


if __name__ == "__main__":
    main()
