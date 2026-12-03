# RBT350 Hands-On 4: Drawing Robot

A marker strapped to the lower leg of our 3-DOF reacher arm (Dynamixel XL-320s)
draws shapes and freehand sketches on paper. You draw on the laptop touchpad in a
browser GUI; the robot plans the pen path, solves inverse kinematics for the pen
tip, and reproduces the drawing while the GUI overlays the pen position measured
by the joint encoders.

![Touchpad GUI after the robot wrote "Arav": the drawing (black), commanded pen path (blue) and encoder-measured pen path (orange)](media/gui_screenshot.png)

*The GUI after the robot wrote "Arav". Black is the touchpad drawing, blue is
the commanded pen path, and orange is the pen position measured by the joint
encoders (solid while the pen is down, dotted while lifted).*

![Commanded vs encoder-measured pen path for a 5 cm square](media/encoder_trace.png)

## Files

| File | What it does |
|---|---|
| `drawer.py` | Core: pen-tip kinematics and IK, paper calibration, stroke planning, robot control with encoder feedback, command-line interface |
| `gui_server.py` | Local web server for the touchpad GUI (standard library only) |
| `gui.html` | The GUI page: canvas, shapes, arm controls, live overlay |
| `paper_calibration.json` | Our paper plane and drawing centre (redo after moving the paper) |
| `reacher/` | Forward kinematics, IK constants and the motor interface from our HO3 |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Connect the U2D2 and power the motors. Everything below is run from this folder.

## Using it

**Touchpad GUI** (what we used for the demo):

```bash
.venv/bin/python gui_server.py              # real robot
.venv/bin/python gui_server.py --backend demo   # no robot, to try the GUI
```

Open <http://localhost:8350>. Press **Park above paper**, then draw on the canvas
(press and hold the touchpad while moving) or add a shape, and press
**Draw on robot**. While it draws, the canvas shows the commanded pen (blue)
and the encoder-measured pen (orange), with progress, live pen height and
tracking error. **Stop** aborts and lifts the pen. **Release / Hold** turn
torque off/on to position the arm by hand, and **Reset motors** clears an XL-320
overload error.

**Command line:**

```bash
.venv/bin/python drawer.py --backend dryrun --shape all          # plan only, saves a plot
.venv/bin/python drawer.py --backend robot --shape circle --size 0.05
```

**Calibration** (once per paper placement):

```bash
.venv/bin/python drawer.py --backend robot --calibrate    # touch the pen to the paper 6+ times
.venv/bin/python drawer.py --backend robot --set_center   # pen on the paper, arm straight ahead
```

## How it works

1. **Pen-tip kinematics.** The pen tip is a fixed offset in the foot frame of
   the HO3 forward kinematics. IK is HO3's Newton / finite-difference Jacobian
   method, applied to the pen tip, with damping and a 0.1 mm tolerance.
2. **Paper calibration.** With torque off, the pen is touched to the paper at
   several spots; a least-squares plane is fitted to the pen positions.
   `--set_center` defines the drawing centre and "forward" direction.
3. **Planning.** Strokes are smoothed (Ramer-Douglas-Peucker), ordered to
   minimise pen-up travel, and turned into timed waypoints: travel at 15 mm
   hover height, lower, draw at 15 mm/s, lift. Every waypoint is solved and
   checked (reach, joint limits, no elbow flips) before the robot moves.
4. **Encoder feedback (sensor in the loop).** Every command reads the joint
   encoders back:
   - *Sag learning*: while the pen is in the air, the error between commanded
     and measured joints is integrated into a correction for gravity sag, then
     frozen before the pen touches the paper.
   - *Contact keeping*: while drawing, if the encoders show the pen has lifted
     off, the arm is nudged down; it never adds force once at the paper.
   - Every run logs commanded vs measured joints and reports tracking error.

## Tuning log

Problems we hit, what the encoder logs showed, and the fix:

| Symptom | Measured cause | Fix |
|---|---|---|
| "Air" circle touched the paper, came out as a jagged square | Shoulder sagged 5-9° at factory gains (P32 I0 D0) while using only 20% torque | Servo gains P64, D8 (mean error < 0.5°) |
| Joints move in jumps (~1 mm steps) | XL-320 resolution is 0.29°; commands were 0.1° per step | Larger shapes; accepted as a hardware limit |
| Oval instead of circle (55 × 45 mm square) | Elbow encoder zero off by +2° (measured with a straightedge), plus pen tilt in the mount | `JOINT_OFFSET_DEG`, then empirical `SHAPE_SCALE_UV` |
| Near side lifts off, far side presses | Model paper height varies ~4.8 mm per 10 cm of reach | Least-squares tilted paper plane from 13 touches |
| Pen caught on paper, hip snapped 19° | Integral action (servo I gain and our first feedback) winding up against friction | I = 0; feedback learns only in the air; torque capped at 40% |
| Arm hunts while standing still | I gain cycling around the 0.29° steps | Hold with I = 0 |
| Shoulder LED flashing red | XL-320 overload shutdown (pushing at the torque cap) | Park / Release / Reset motors buttons; drawing refuses if a motor reports an error |

## Known limitations

- Line quality is limited by the 0.29° servo resolution (~1 mm at the pen).
- The rubber-band pen mount flexes; a spring-loaded, vertically sliding mount
  would keep pressure constant.
- Calibration constants (`JOINT_OFFSET_DEG`, `SHAPE_SCALE_UV`, pen offset) are
  specific to our robot and pen mounting.
