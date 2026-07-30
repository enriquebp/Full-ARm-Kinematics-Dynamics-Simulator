"""
urdf_kinematics_preview.py
============================
Previsualizador de cinemática de un URDF SIN necesidad de Isaac Sim.

Parsea el archivo .urdf directamente (ElementTree), construye el árbol
cinemático padre->hijo, y calcula la cinemática directa (forward kinematics)
real a partir de los <origin>, <axis> y <limit> de cada <joint> — usando las
mismas convenciones que usaría PhysX/Isaac Sim (rpy intrínseco, eje-ángulo
de Rodrigues para joints revolute).

Sirve para validar que la estructura del URDF (arm_shoulder_elbow.urdf) es
cinemáticamente correcta ANTES de instalar Isaac Sim: cadenas padre-hijo,
límites articulares, y que el brazo se ve/mueve como se espera.

Uso:
    python urdf_kinematics_preview.py [ruta_al.urdf]
    (por defecto busca arm_shoulder_elbow.urdf en la misma carpeta)

Requisitos:
    pip install PyQt6 matplotlib numpy
"""

import sys
import os
import math
import xml.etree.ElementTree as ET

import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QGroupBox, QLabel, QSlider, QDoubleSpinBox, QSizePolicy, QScrollArea
)
from PyQt6.QtCore import Qt

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# --------------------------------------------------------------------------
# Utilidades de transformaciones homogéneas 4x4
# --------------------------------------------------------------------------
def rpy_to_matrix(roll, pitch, yaw):
    """Convención URDF: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle_matrix(axis, theta):
    """Rotación de Rodrigues alrededor de un eje arbitrario (para joints
    revolute cuyo <axis> no sea necesariamente X, Y o Z puro)."""
    axis = np.array(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return np.eye(3)
    axis = axis / n
    x, y, z = axis
    c, s = math.cos(theta), math.sin(theta)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def make_transform(xyz, rpy_or_R):
    T = np.eye(4)
    if isinstance(rpy_or_R, tuple) or (isinstance(rpy_or_R, np.ndarray) and rpy_or_R.shape == (3,)):
        T[:3, :3] = rpy_to_matrix(*rpy_or_R)
    else:
        T[:3, :3] = rpy_or_R
    T[:3, 3] = xyz
    return T


# --------------------------------------------------------------------------
# Parser de URDF (subconjunto suficiente para geometría simple + joints)
# --------------------------------------------------------------------------
def parse_xyz(elem, tag="origin", attr="xyz"):
    o = elem.find(tag)
    if o is None or o.get(attr) is None:
        return np.zeros(3)
    return np.array([float(v) for v in o.get(attr).split()])


def parse_rpy(elem, tag="origin"):
    o = elem.find(tag)
    if o is None or o.get("rpy") is None:
        return np.zeros(3)
    return np.array([float(v) for v in o.get("rpy").split()])


def parse_geometry(visual_elem):
    geom = visual_elem.find("geometry")
    if geom is None:
        return None
    box = geom.find("box")
    if box is not None:
        return {"type": "box", "size": [float(v) for v in box.get("size").split()]}
    cyl = geom.find("cylinder")
    if cyl is not None:
        return {"type": "cylinder", "radius": float(cyl.get("radius")), "length": float(cyl.get("length"))}
    sph = geom.find("sphere")
    if sph is not None:
        return {"type": "sphere", "radius": float(sph.get("radius"))}
    return None


def parse_urdf(path):
    tree = ET.parse(path)
    root = tree.getroot()

    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        visual = link.find("visual")
        geometry = parse_geometry(visual) if visual is not None else None
        vis_xyz = parse_xyz(visual) if visual is not None else np.zeros(3)
        vis_rpy = parse_rpy(visual) if visual is not None else np.zeros(3)
        links[name] = {"geometry": geometry, "vis_xyz": vis_xyz, "vis_rpy": vis_rpy}

    joints = []
    for j in root.findall("joint"):
        jtype = j.get("type")
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        origin_xyz = parse_xyz(j)
        origin_rpy = parse_rpy(j)
        axis_elem = j.find("axis")
        axis = np.array([float(v) for v in axis_elem.get("xyz").split()]) if axis_elem is not None else np.array([1.0, 0, 0])
        limit_elem = j.find("limit")
        lower = float(limit_elem.get("lower")) if limit_elem is not None and limit_elem.get("lower") else 0.0
        upper = float(limit_elem.get("upper")) if limit_elem is not None and limit_elem.get("upper") else 0.0
        joints.append({
            "name": j.get("name"), "type": jtype, "parent": parent, "child": child,
            "origin_xyz": origin_xyz, "origin_rpy": origin_rpy, "axis": axis,
            "lower": lower, "upper": upper,
        })

    child_links = {j["child"] for j in joints}
    root_candidates = [name for name in links if name not in child_links]
    root_link = root_candidates[0] if root_candidates else next(iter(links))

    return links, joints, root_link


def compute_world_transforms(root_link, joints, joint_angles):
    joints_by_parent = {}
    for j in joints:
        joints_by_parent.setdefault(j["parent"], []).append(j)

    transforms = {root_link: np.eye(4)}
    stack = [root_link]
    while stack:
        parent = stack.pop()
        for j in joints_by_parent.get(parent, []):
            angle = joint_angles.get(j["name"], 0.0) if j["type"] in ("revolute", "continuous") else 0.0
            T_origin = make_transform(j["origin_xyz"], j["origin_rpy"])
            T_axis = np.eye(4)
            if j["type"] in ("revolute", "continuous"):
                T_axis[:3, :3] = axis_angle_matrix(j["axis"], angle)
            T_joint = T_origin @ T_axis
            transforms[j["child"]] = transforms[parent] @ T_joint
            stack.append(j["child"])
    return transforms


# --------------------------------------------------------------------------
# Slider con spinbox sincronizado (en grados)
# --------------------------------------------------------------------------
class LabeledSlider(QWidget):
    def __init__(self, label, minimum_deg, maximum_deg, value_deg, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        top = QHBoxLayout()
        self.label = QLabel(label)
        self.label.setStyleSheet("color:#c9d1d9; font-weight:600;")
        top.addWidget(self.label)
        top.addStretch()
        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(1)
        self.spin.setMinimum(minimum_deg)
        self.spin.setMaximum(maximum_deg)
        self.spin.setSingleStep(1.0)
        self.spin.setValue(value_deg)
        self.spin.setSuffix(" °")
        self.spin.setFixedWidth(90)
        top.addWidget(self.spin)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(int(minimum_deg * 10))
        self.slider.setMaximum(int(maximum_deg * 10))
        self.slider.setValue(int(value_deg * 10))
        layout.addWidget(self.slider)

        self.slider.valueChanged.connect(self._slider_changed)
        self.spin.valueChanged.connect(self._spin_changed)

    def _slider_changed(self, v):
        self.spin.blockSignals(True)
        self.spin.setValue(v / 10.0)
        self.spin.blockSignals(False)

    def _spin_changed(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(int(v * 10))
        self.slider.blockSignals(False)

    def value_deg(self):
        return self.spin.value()


# --------------------------------------------------------------------------
# Ventana principal
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, urdf_path):
        super().__init__()
        self.setWindowTitle(f"URDF Kinematics Preview — {os.path.basename(urdf_path)}")
        self.resize(1300, 820)
        self.setStyleSheet("""
            QMainWindow { background-color: #0d1117; }
            QGroupBox {
                color: #f0f0f0; font-weight: bold; border: 1px solid #30363d;
                border-radius: 8px; margin-top: 10px; padding: 8px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QLabel { color: #c9d1d9; }
        """)

        self.links, self.joints, self.root_link = parse_urdf(urdf_path)
        print(f"Root link detectado: {self.root_link}")
        print(f"Links: {list(self.links.keys())}")
        print(f"Joints: {[(j['name'], j['type'], j['parent'], '->', j['child']) for j in self.joints]}")

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # ---------------- Panel izquierdo: un slider por joint móvil ----------------
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        box = QGroupBox("Joint Angles (desde límites del URDF)")
        box_layout = QVBoxLayout(box)

        self.sliders = {}
        for j in self.joints:
            if j["type"] not in ("revolute", "continuous"):
                continue
            lo_deg = math.degrees(j["lower"])
            hi_deg = math.degrees(j["upper"])
            default_deg = max(lo_deg, min(hi_deg, 0.0))
            s = LabeledSlider(j["name"], lo_deg, hi_deg, default_deg)
            s.slider.valueChanged.connect(self.update_all)
            s.spin.valueChanged.connect(self.update_all)
            box_layout.addWidget(s)
            self.sliders[j["name"]] = s

        box_layout.addStretch()
        left_layout.addWidget(box)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left_container)
        scroll.setFixedWidth(340)
        scroll.setStyleSheet("QScrollArea { border: none; background-color: #0d1117; }")

        # ---------------- Centro: vista 3D ----------------
        center_box = QGroupBox("Forward Kinematics (validación sin Isaac Sim)")
        center_layout = QVBoxLayout(center_box)
        self.fig = Figure(figsize=(7, 7), facecolor="#0d1117")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.ax = self.fig.add_subplot(111, projection="3d")
        center_layout.addWidget(self.canvas)

        root.addWidget(scroll)
        root.addWidget(center_box, stretch=1)

        self.update_all()

    # ----------------------------------------------------------------
    def update_all(self):
        angles = {name: math.radians(s.value_deg()) for name, s in self.sliders.items()}
        transforms = compute_world_transforms(self.root_link, self.joints, angles)
        self._draw(transforms)

    def _draw(self, transforms):
        ax = self.ax
        ax.clear()
        ax.set_facecolor("#0d1117")
        self.fig.patch.set_facecolor("#0d1117")

        all_points = []

        for link_name, T_link in transforms.items():
            geom = self.links.get(link_name, {}).get("geometry")
            if geom is None:
                continue
            vis_xyz = self.links[link_name]["vis_xyz"]
            vis_rpy = self.links[link_name]["vis_rpy"]
            T_vis = T_link @ make_transform(vis_xyz, vis_rpy)
            R = T_vis[:3, :3]
            p = T_vis[:3, 3]

            if geom["type"] == "cylinder":
                half = geom["length"] / 2.0
                p1 = p + R @ np.array([0, 0, -half])
                p2 = p + R @ np.array([0, 0, half])
                ax.plot(*zip(p1, p2), linewidth=max(2, geom["radius"] * 300), solid_capstyle="round",
                        color="#7fb3ff" if "upper" in link_name else ("#66d17a" if "forearm" in link_name else "#8b949e"))
                all_points.extend([p1, p2])

            elif geom["type"] == "sphere":
                ax.scatter(*p, s=max(30, geom["radius"] * 4000), color="#e8543f")
                all_points.append(p)

            elif geom["type"] == "box":
                sx, sy, sz = geom["size"]
                corners_local = np.array([
                    [dx * sx / 2, dy * sy / 2, dz * sz / 2]
                    for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)
                ])
                corners_world = np.array([p + R @ c for c in corners_local])
                edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                         (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
                for a, b in edges:
                    ax.plot(*zip(corners_world[a], corners_world[b]), color="#3a4048", linewidth=1.2)
                all_points.extend(list(corners_world))

        # Puntos de articulación (para ver la cadena aunque falte geometría)
        for link_name, T_link in transforms.items():
            p = T_link[:3, 3]
            ax.scatter(*p, s=15, color="white")
            all_points.append(p)

        if all_points:
            pts = np.array(all_points)
            center = pts.mean(axis=0)
            max_range = max(0.3, (pts.max(axis=0) - pts.min(axis=0)).max() * 0.6)
        else:
            center = np.zeros(3)
            max_range = 0.5

        ax.set_xlim(center[0] - max_range, center[0] + max_range)
        ax.set_ylim(center[1] - max_range, center[1] + max_range)
        ax.set_zlim(center[2] - max_range, center[2] + max_range)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X (m)", color="#c9d1d9")
        ax.set_ylabel("Y (m)", color="#c9d1d9")
        ax.set_zlabel("Z (m)", color="#c9d1d9")
        ax.tick_params(colors="#8b949e")
        ax.view_init(elev=15, azim=-60)

        self.canvas.draw()


def main():
    default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "arm_shoulder_elbow.urdf")
    urdf_path = sys.argv[1] if len(sys.argv) > 1 else default_path
    if not os.path.isfile(urdf_path):
        print(f"ERROR: no se encontró el archivo URDF en: {urdf_path}")
        sys.exit(1)

    app = QApplication(sys.argv)
    window = MainWindow(urdf_path)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
