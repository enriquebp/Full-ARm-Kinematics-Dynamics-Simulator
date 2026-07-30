# Full-Arm Kinematics & Exoskeleton Simulator

A PyQt6 desktop application that simulates the human shoulder (3 rotational
degrees of freedom) and elbow (1 degree of freedom) using **quaternion-based
kinematics** driven by a **URDF** description — the same URDF that can be
imported directly into **NVIDIA Isaac Sim** for physics-based validation.

The simulator is instrumented with 3 simulated IMU sensors (torso, upper arm,
forearm) and estimates, in real time, the external gravitational torque at
each joint, the torque contributed by an assistive exoskeleton, and the
residual torque the human muscles must supply.

![IMU placement reference](assets/arm_reference.png)

## Features



https://github.com/user-attachments/assets/bee463a8-f964-47ef-8b3c-79f2d3db949b



https://github.com/user-attachments/assets/3aa0dca9-c1b3-4d00-85d2-7166357a40cd



- **URDF-driven kinematics** — a single source of truth (`arm_shoulder_elbow.urdf`)
  drives both this simulator and an optional NVIDIA Isaac Sim bridge, so the
  kinematic chain is guaranteed to match between the two.
- **Quaternion mathematics** — full pipeline (Euler→quaternion, Hamilton
  product, conjugate/inverse, rotation matrices, relative-orientation
  extraction) computed and displayed live, exactly as a real IMU-based
  motion-capture system would.
- **Biomechanical torque model** — per-joint external torque, exoskeleton
  assist torque (percentage or absolute Nm mode), and residual human torque,
  with configurable ergonomic fatigue alert thresholds.
- **Interactive 3D visualization** — mouse-orbit and scroll-zoom, camera
  presets (Top / Side / Front / Default), IMU axis triads, a live hand
  trajectory trail with floor shadow, a gravity-vector reference, and a
  pulsing golden glow that highlights whichever segment is currently
  receiving exoskeleton assistance.
- **Automatic animation** — a Lissajous-style joint sweep (shoulder, elbow,
  or both) with adjustable speed, for hands-free demos.
- **IMU Sensors tab** — collapsible Roll/Pitch/Yaw perturbation sliders per
  sensor, to test misalignment / calibration-error scenarios.
- **Equations tab** — every formula used by the simulator, rendered directly
  in the app.
- **Full window controls** — minimize, maximize/restore, full screen (F11),
  and close (Ctrl+Q), independent of the OS window manager.

## Project Structure

```
.
├── full_arm_exoskeleton_simulator.py   # Main PyQt6 application (run this)
├── arm_shoulder_elbow.urdf             # Kinematic chain definition (shared with Isaac Sim)
├── assets/
│   └── arm_reference.png               # IMU placement reference diagram
├── tools/
│   ├── urdf_kinematics_preview.py      # Lightweight URDF forward-kinematics viewer (no Isaac Sim needed)
│   └── isaac_sim_bridge_arm.py         # Standalone Isaac Sim script that drives the same URDF
├── docs/
│   └── Full_Arm_Simulator_Documentation.docx   # Full technical documentation (equations, model, limitations)
├── requirements.txt
└── LICENSE
```

## Installation

Requires Python 3.9–3.12.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the main simulator:

```bash
python full_arm_exoskeleton_simulator.py
```

Preview the URDF kinematics only, without installing Isaac Sim:

```bash
python tools/urdf_kinematics_preview.py
```

Drive the same URDF inside NVIDIA Isaac Sim (requires an Isaac Sim
installation; run with Isaac Sim's own Python interpreter, not a system
Python):

```bash
./python.sh tools/isaac_sim_bridge_arm.py
```

## Documentation

See [`docs/Full_Arm_Simulator_Documentation.docx`](docs/Full_Arm_Simulator_Documentation.docx)
for the full technical writeup, including:

- Quaternion mathematics (Hamilton product, conjugate, Euler conversion, rotation matrices)
- Forward kinematics chain formulation
- Anatomical axis convention (and a documented engineering fix for an
  earlier shoulder flexion/abduction axis mix-up)
- Joint angle extraction formulas, including their range limitations and a
  recommended full-range alternative
- The complete biomechanical torque model
- Default parameters, limitations, and recommendations for future work

## Limitations

This is a research/teaching simulator, not a validated clinical or
industrial tool. Notable simplifications (documented in full in
`docs/`):

- Torque uses a simplified per-joint sine/cosine lever-arm formula rather
  than a full 3D cross-product.
- IMU quaternions are synthetic (derived from the same ground-truth joint
  angles), so sensor noise, drift, and soft-tissue artifact are not modeled.
- The shoulder is modeled as 3 sequential revolute joints (a common URDF
  technique to emulate a ball joint), not a true spherical joint.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.





## Author

Dr.-Ing. Enrique Bances
