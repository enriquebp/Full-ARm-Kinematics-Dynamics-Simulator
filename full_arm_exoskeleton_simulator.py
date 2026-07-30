"""
urdf_kinematics_preview.py
============================
Previsualizador completo de cinemática URDF con:
- Estilo UI Dark CAD con fondo negro/gris oscuro.
- Leyenda limpia: Sin etiquetas de "Upper Arm" ni "Forearm".
- Leyenda ubicada dinámicamente por encima del sector de Azim / Elev / Zoom.
- Control Panel ajustado para visualización óptima de las 4 pestañas (incluyendo Ecuaciones).
- Barra de herramientas superior (QToolBar) para accesos rápidos.
- Paneles colapsables (Acordeón) para los sensores IMU.
- Toggle Switch moderno para unidades de Exoesqueleto (% / Nm).
- Seguimiento de trayectoria 3D en tiempo real.
- Gráficas de Torque vs Ángulo con curvas de Torque Humano, Torque Exo y Torque Neto.
- Imagen de referencia visual en la pestaña Kinematics.
- Pestaña de Ecuaciones con tipografía ampliada (más grande) y la figura posicionada exactamente debajo del bloque superior.
"""

import sys
import os
import math
import xml.etree.ElementTree as ET

import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, 
    QGroupBox, QLabel, QSlider, QDoubleSpinBox, QSizePolicy, QScrollArea, 
    QPushButton, QComboBox, QToolBar, QDockWidget, QTabWidget, QToolButton, QCheckBox
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPainter, QColor, QPixmap, QKeySequence, QShortcut

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# --------------------------------------------------------------------------
# Utilidades de transformaciones homogéneas y Cuaterniones
# --------------------------------------------------------------------------
def rpy_to_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def matrix_to_quaternion(R):
    tr = np.trace(R)
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    return np.array([w, x, y, z])


def axis_angle_matrix(axis, theta):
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
# Parser de URDF Base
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
        lower, upper = 0.0, 0.0
        if limit_elem is not None:
            lower_str = limit_elem.get("lower")
            upper_str = limit_elem.get("upper")
            if lower_str is not None:
                lower = float(lower_str)
            if upper_str is not None:
                upper = float(upper_str)

        joints.append({
            "name": j.get("name"), "type": jtype, "parent": parent, "child": child,
            "origin_xyz": origin_xyz, "origin_rpy": origin_rpy, "axis": axis,
            "lower": lower, "upper": upper,
        })

    child_links = {j["child"] for j in joints}
    root_candidates = [name for name in links if name not in child_links]
    root_link = root_candidates[0] if root_candidates else next(iter(links))

    return links, joints, root_link


# --------------------------------------------------------------------------
# Componentes UI Personalizados
# --------------------------------------------------------------------------
class ToggleSwitch(QCheckBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(48, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        bg_color = QColor("#1f6feb") if self.isChecked() else QColor("#262626")
        handle_color = QColor("#ffffff")

        p.setBrush(bg_color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(0, 0, self.width(), self.height(), 11, 11)

        x_pos = 28 if self.isChecked() else 3
        p.setBrush(handle_color)
        p.drawEllipse(x_pos, 3, 16, 16)


class CollapsiblePanel(QWidget):
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        
        self.toggle_button = QToolButton()
        self.toggle_button.setText(f"▶  {title}")
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.setStyleSheet("""
            QToolButton {
                border: 1px solid #262626;
                background-color: #121212;
                color: #58a6ff;
                font-weight: bold;
                text-align: left;
                padding: 6px;
                border-radius: 4px;
                font-size: 11px;
            }
            QToolButton:hover {
                background-color: #1f1f1f;
                color: #ffffff;
            }
            QToolButton:checked {
                background-color: #1f6feb;
                color: #ffffff;
            }
        """)
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.toggle_button.clicked.connect(self.on_toggle)

        self.content_area = QWidget()
        self.content_area.setVisible(False)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)
        layout.addWidget(self.toggle_button)
        layout.addWidget(self.content_area)

    def on_toggle(self, checked):
        arrow = "▼" if checked else "▶"
        title_text = self.toggle_button.text()[3:]
        self.toggle_button.setText(f"{arrow}  {title_text}")
        self.content_area.setVisible(checked)

    def setContentLayout(self, layout):
        self.content_area.setLayout(layout)


class LabeledSlider(QWidget):
    def __init__(self, label, minimum, maximum, value, suffix=" °", decimals=1, accent_color="#58a6ff", parent=None):
        super().__init__(parent)
        self.decimals = decimals
        self.scale = 10 ** decimals

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(label)
        self.label.setStyleSheet(f"color:{accent_color}; font-weight:700; font-size:11px; background: transparent;")
        top.addWidget(self.label)
        top.addStretch()
        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setMinimum(minimum)
        self.spin.setMaximum(maximum)
        self.spin.setSingleStep(1.0 if decimals == 1 else 0.1)
        self.spin.setValue(value)
        self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(80)
        self.spin.setStyleSheet(f"background-color: #080808; color: {accent_color}; border: 1px solid #262626; border-radius: 4px; font-size: 11px; font-weight: bold;")
        top.addWidget(self.spin)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(int(minimum * self.scale))
        self.slider.setMaximum(int(maximum * self.scale))
        self.slider.setValue(int(value * self.scale))
        self.slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{ border: 1px solid #262626; height: 4px; background: #080808; border-radius: 2px; }}
            QSlider::sub-page:horizontal {{ background: {accent_color}; border-radius: 2px; }}
            QSlider::handle:horizontal {{ background: #f0f6fc; border: 1px solid {accent_color}; width: 12px; margin: -4px 0; border-radius: 6px; }}
        """)
        layout.addWidget(self.slider)

        self.slider.valueChanged.connect(self._slider_changed)
        self.spin.valueChanged.connect(self._spin_changed)

    def _slider_changed(self, v):
        self.spin.blockSignals(True)
        self.spin.setValue(v / self.scale)
        self.spin.blockSignals(False)

    def _spin_changed(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(int(v * self.scale))
        self.slider.blockSignals(False)

    def value(self):
        return self.spin.value()

    def setValue(self, val):
        self.spin.setValue(val)


# --------------------------------------------------------------------------
# Triada de ejes (X/Y/Z) para IMU
# --------------------------------------------------------------------------
def draw_axis_triad(ax, position, R, length=0.06, label=None, label_color="#c9d1d9",
                     linewidth=2.4, add_legend_labels=False):
    axis_specs = [
        (R[:, 0], "#e5484d", "IMU X-axis"),
        (R[:, 1], "#2ea043", "IMU Y-axis"),
        (R[:, 2], "#58a6ff", "IMU Z-axis"),
    ]
    for direction, color, axis_label in axis_specs:
        d = direction * length
        ax.quiver(position[0], position[1], position[2],
                  d[0], d[1], d[2],
                  color=color, linewidth=linewidth, arrow_length_ratio=0.35,
                  label=axis_label if add_legend_labels else None)
    if label:
        ax.text(position[0], position[1], position[2] + length * 1.3, label,
                color=label_color, fontsize=8, fontweight="bold", ha="center")


# --------------------------------------------------------------------------
# Canvas 3D Interactivo
# --------------------------------------------------------------------------
class InteractiveCanvas3D(FigureCanvasQTAgg):
    def __init__(self, fig, main_window):
        super().__init__(fig)
        self.main_window = main_window
        self.press_pos = None

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        current_zoom = self.main_window.slider_zoom.value()
        if delta > 0:
            new_zoom = min(3.0, current_zoom * 1.1)
        else:
            new_zoom = max(0.1, current_zoom / 1.1)
        self.main_window.slider_zoom.setValue(new_zoom)
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press_pos = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self.press_pos is not None:
            dx = event.pos().x() - self.press_pos.x()
            dy = event.pos().y() - self.press_pos.y()
            self.press_pos = event.pos()
            
            azim = self.main_window.slider_azim.value() - dx * 0.5
            elev = self.main_window.slider_elev.value() + dy * 0.5
            
            azim = max(-180.0, min(180.0, azim))
            elev = max(-90.0, min(90.0, elev))
            
            self.main_window.updating_cam = True
            self.main_window.slider_azim.setValue(azim)
            self.main_window.slider_elev.setValue(elev)
            self.main_window.updating_cam = False
            self.main_window.update_all()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press_pos = None
        super().mouseReleaseEvent(event)


# --------------------------------------------------------------------------
# Ventana Principal
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, urdf_path):
        super().__init__()
        self.setWindowTitle(f"CAD Kinematics & Exoskeleton Simulator — {os.path.basename(urdf_path)} | Dr.-Ing. Enrique Bances")

        # Tamaño inicial calculado a partir del área disponible de la pantalla
        # (no un valor fijo como 1920x1000), y ventana centrada. Esto evita
        # que en pantallas más pequeñas la ventana se abra más grande que el
        # escritorio, empujando la barra de título fuera del área visible.
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        if avail is not None:
            target_w = min(1920, int(avail.width() * 0.92))
            target_h = min(1000, int(avail.height() * 0.90))
            self.resize(target_w, target_h)
            self.move(avail.x() + (avail.width() - target_w) // 2,
                      avail.y() + (avail.height() - target_h) // 2)
        else:
            self.resize(1280, 800)
        
        self.setDockNestingEnabled(True)

        self.setStyleSheet("""
            QMainWindow { background-color: #080808; }
            QWidget { background-color: #080808; color: #c9d1d9; }
            QGroupBox {
                color: #f0f6fc; font-weight: bold; border: 1px solid #262626;
                border-radius: 6px; margin-top: 6px; padding: 6px; background-color: #121212;
                font-size: 12px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #58a6ff; background-color: #121212; }
            QLabel { color: #c9d1d9; font-size: 11px; background: transparent; }
            QPushButton {
                background-color: #121212; color: #c9d1d9; border: 1px solid #262626;
                border-radius: 4px; padding: 5px 10px; font-weight: bold; font-size: 11px;
            }
            QPushButton:hover { background-color: #1f1f1f; color: #ffffff; border-color: #444444; }
            QPushButton:pressed { background-color: #1f6feb; border-color: #58a6ff; }
            QDockWidget {
                color: #f0f6fc; font-weight: bold; font-size: 12px;
                background-color: #080808;
            }
            QDockWidget::title {
                background: #121212; padding: 6px; border: 1px solid #262626; border-radius: 4px;
            }
            QTabWidget::pane { border: 1px solid #262626; background: #080808; border-radius: 4px; }
            QTabBar::tab { background: #121212; color: #8b949e; padding: 6px 8px; font-weight: bold; font-size: 11px; border: 1px solid #262626; }
            QTabBar::tab:selected { background: #1f6feb; color: #ffffff; border-color: #58a6ff; }
            QComboBox { background-color: #121212; color: #c9d1d9; border: 1px solid #262626; border-radius: 4px; padding: 2px 5px; font-size: 11px; }
            QScrollArea { border: none; background-color: #080808; }
        """)

        self.base_links, self.base_joints, self.root_link = parse_urdf(urdf_path)
        self.hand_trail = []

        # ================= BARRA DE HERRAMIENTAS SUPERIOR (TOOLBAR) =================
        toolbar = QToolBar("Main Controls")
        toolbar.setMovable(False)
        toolbar.setStyleSheet("QToolBar { background: #121212; border-bottom: 1px solid #262626; padding: 4px; spacing: 8px; }")
        self.addToolBar(toolbar)

        self.btn_reset_angles = QPushButton("🔄 Reset Joint Angles")
        self.btn_reset_angles.clicked.connect(self.reset_angles)
        toolbar.addWidget(self.btn_reset_angles)

        toolbar.addSeparator()

        self.btn_anim_play = QPushButton("▶ Play Animation")
        self.btn_anim_play.setCheckable(True)
        self.btn_anim_play.setStyleSheet("background-color: #238636; color: #ffffff; border: none; font-weight: bold;")
        self.btn_anim_play.clicked.connect(self.toggle_animation)
        toolbar.addWidget(self.btn_anim_play)

        self.btn_anim_reset = QPushButton("⏹ Stop")
        self.btn_anim_reset.clicked.connect(self.stop_animation)
        toolbar.addWidget(self.btn_anim_reset)

        self.combo_anim_mode = QComboBox()
        self.combo_anim_mode.addItems(["Both (Shoulder + Elbow)", "Shoulder only (Flex+Abd)", "Elbow only"])
        toolbar.addWidget(QLabel(" Mode:"))
        toolbar.addWidget(self.combo_anim_mode)

        toolbar.addSeparator()

        self.btn_top = QPushButton(" Top")
        self.btn_side = QPushButton(" Side")
        self.btn_front = QPushButton(" Front")
        self.btn_def_view = QPushButton(" Default View")
        for btn in (self.btn_top, self.btn_side, self.btn_front, self.btn_def_view):
            toolbar.addWidget(btn)

        toolbar.addSeparator()

        self.btn_clear_trail = QPushButton("🧹 Clear Trail")
        self.btn_clear_trail.setStyleSheet("color: #d29922;")
        self.btn_clear_trail.clicked.connect(self.clear_hand_trail)
        toolbar.addWidget(self.btn_clear_trail)

        # ---- Controles de ventana propios (por si el gestor de ventanas no
        # muestra la barra de título nativa: minimizar / maximizar / pantalla
        # completa / cerrar quedan siempre accesibles desde aquí) ----
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        toolbar.addSeparator()

        self.btn_win_min = QPushButton("🗕")
        self.btn_win_min.setToolTip("Minimize")
        self.btn_win_min.setFixedWidth(34)
        self.btn_win_min.clicked.connect(self.showMinimized)
        toolbar.addWidget(self.btn_win_min)

        self.btn_win_max = QPushButton("🗖")
        self.btn_win_max.setToolTip("Maximize / Restore")
        self.btn_win_max.setFixedWidth(34)
        self.btn_win_max.clicked.connect(self.toggle_maximize_restore)
        toolbar.addWidget(self.btn_win_max)

        self.btn_win_fullscreen = QPushButton("⛶")
        self.btn_win_fullscreen.setToolTip("Full Screen (F11)")
        self.btn_win_fullscreen.setCheckable(True)
        self.btn_win_fullscreen.setFixedWidth(34)
        self.btn_win_fullscreen.clicked.connect(self.toggle_fullscreen)
        toolbar.addWidget(self.btn_win_fullscreen)

        self.btn_win_close = QPushButton("✕")
        self.btn_win_close.setToolTip("Close (Ctrl+Q)")
        self.btn_win_close.setFixedWidth(34)
        self.btn_win_close.setStyleSheet(
            "QPushButton { background-color: #3b1214; color: #f85149; border: 1px solid #5a1a1d; font-weight: bold; }"
            "QPushButton:hover { background-color: #f85149; color: #ffffff; }"
        )
        self.btn_win_close.clicked.connect(self.close)
        toolbar.addWidget(self.btn_win_close)

        QShortcut(QKeySequence("F11"), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)
        QShortcut(QKeySequence("Escape"), self, activated=self.exit_fullscreen_only)

        # ================= PANEL IZQUIERDO =================
        left_dock = QDockWidget(" Control & Configuration Panel", self)
        left_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        left_dock.setMinimumWidth(380)

        tab_left = QTabWidget()
        tab_left.setMinimumWidth(360)

        # --- TAB 1: Kinematics & Animation ---
        tab_kinematics = QWidget()
        layout_tab_kin = QVBoxLayout(tab_kinematics)
        
        box_joints = QGroupBox("Joint Angles (Rad / Deg)")
        box_joints_layout = QVBoxLayout(box_joints)
        self.sliders = {}
        joint_colors = {"shoulder_flex": "#f85149", "shoulder_abd": "#58a6ff", "elbow_flex": "#3fb950"}

        for j in self.base_joints:
            if j["type"] not in ("revolute", "continuous"):
                continue
            lo_deg = math.degrees(j["lower"])
            hi_deg = math.degrees(j["upper"])
            default_deg = max(lo_deg, min(hi_deg, 0.0))
            color = joint_colors.get(j["name"], "#58a6ff")
            s = LabeledSlider(j["name"], lo_deg, hi_deg, default_deg, accent_color=color)
            s.slider.valueChanged.connect(self.update_all)
            s.spin.valueChanged.connect(self.update_all)
            box_joints_layout.addWidget(s)
            self.sliders[j["name"]] = s

        layout_tab_kin.addWidget(box_joints)

        box_anim_cfg = QGroupBox("Animation Parameters")
        box_anim_cfg_layout = QVBoxLayout(box_anim_cfg)
        self.slider_anim_speed = LabeledSlider("Anim Speed", 0.1, 3.0, 2.0, suffix="x", decimals=2, accent_color="#d29922")
        box_anim_cfg_layout.addWidget(self.slider_anim_speed)
        self.lbl_anim_status = QLabel("Status: Stopped")
        self.lbl_anim_status.setStyleSheet("color: #8b949e; font-style: italic;")
        box_anim_cfg_layout.addWidget(self.lbl_anim_status)
        layout_tab_kin.addWidget(box_anim_cfg)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        assets_dir = os.path.join(base_dir, "assets")
        
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            possible_path = os.path.join(assets_dir, f"arm_reference{ext}")
            if os.path.isfile(possible_path):
                img_path = possible_path
                break

        if img_path:
            box_img = QGroupBox("IMU Placement Reference")
            box_img_layout = QVBoxLayout(box_img)
            box_img_layout.setContentsMargins(4, 4, 4, 4)
            
            lbl_img = QLabel()
            pixmap = QPixmap(img_path)
            if not pixmap.isNull():
                # Imagen panoramica (~1.75:1) con texto pequeno (theta, X/Y/Z):
                # se muestra a todo el ancho del panel izquierdo para que sea
                # legible, en vez de un recuadro chico con espacio desperdiciado
                # al costado (por eso el layout es vertical, no horizontal).
                lbl_img.setPixmap(pixmap.scaled(340, 260, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
                box_img_layout.addWidget(lbl_img)
                layout_tab_kin.addWidget(box_img)

        layout_tab_kin.addStretch()

        # --- TAB 2: Physical Parameters & Exo ---
        tab_physics = QWidget()
        layout_tab_phys = QVBoxLayout(tab_physics)

        box_unit = QGroupBox("Exoskeleton Mode")
        unit_layout = QHBoxLayout(box_unit)
        unit_layout.addWidget(QLabel("Mode (% / Nm):"))
        self.switch_exo_unit = ToggleSwitch()
        self.switch_exo_unit.stateChanged.connect(self.on_exo_unit_changed)
        self.lbl_unit_mode = QLabel("<b>Percentage (%)</b>")
        self.lbl_unit_mode.setStyleSheet("color: #58a6ff;")
        unit_layout.addWidget(self.switch_exo_unit)
        unit_layout.addWidget(self.lbl_unit_mode)
        unit_layout.addStretch()
        layout_tab_phys.addWidget(box_unit)

        box_physics_sliders = QGroupBox("Arm Geometry & Exoskeleton Assistance")
        box_physics_layout = QVBoxLayout(box_physics_sliders)

        self.phys_sliders = {
            "upper_arm_len": LabeledSlider("Upper Arm Len", 0.2, 0.5, 0.3, suffix=" m", decimals=2, accent_color="#8b949e"),
            "forearm_len": LabeledSlider("Forearm Len", 0.15, 0.4, 0.27, suffix=" m", decimals=2, accent_color="#8b949e"),
            "upper_arm_mass": LabeledSlider("Upper Arm Mass", 0.5, 5.0, 2.0, suffix=" kg", decimals=1, accent_color="#8b949e"),
            "forearm_mass": LabeledSlider("Forearm Mass", 0.5, 4.0, 1.5, suffix=" kg", decimals=1, accent_color="#8b949e"),
            "payload_mass": LabeledSlider("Payload Mass", 0.0, 10.0, 3.0, suffix=" kg", decimals=1, accent_color="#d29922"),
            "shoulder_flex_exo": LabeledSlider("Sh. Flex Exo Assist", 0.0, 100.0, 0.0, suffix=" %", decimals=1, accent_color="#f85149"),
            "shoulder_abd_exo": LabeledSlider("Sh. Abd Exo Assist", 0.0, 100.0, 0.0, suffix=" %", decimals=1, accent_color="#58a6ff"),
            "elbow_exo": LabeledSlider("Elbow Exo Assist", 0.0, 100.0, 0.0, suffix=" %", decimals=1, accent_color="#3fb950"),
        }
        for key, s in self.phys_sliders.items():
            s.slider.valueChanged.connect(self.update_all)
            s.spin.valueChanged.connect(self.update_all)
            box_physics_layout.addWidget(s)

        layout_tab_phys.addWidget(box_physics_sliders)
        layout_tab_phys.addStretch()

        # --- TAB 3: IMU Sensors ---
        tab_imus = QWidget()
        layout_tab_imus = QVBoxLayout(tab_imus)
        self.imu_sliders = {}

        for imu_name in ["IMU_Torso", "IMU_UpperArm", "IMU_Forearm"]:
            panel = CollapsiblePanel(imu_name)
            panel_layout = QVBoxLayout()
            
            s_roll = LabeledSlider(f"Roll", -180.0, 180.0, 0.0, suffix=" °", decimals=1, accent_color="#8b949e")
            s_pitch = LabeledSlider(f"Pitch", -180.0, 180.0, 0.0, suffix=" °", decimals=1, accent_color="#8b949e")
            s_yaw = LabeledSlider(f"Yaw", -180.0, 180.0, 0.0, suffix=" °", decimals=1, accent_color="#8b949e")
            
            for s in (s_roll, s_pitch, s_yaw):
                s.slider.valueChanged.connect(self.update_all)
                s.spin.valueChanged.connect(self.update_all)
                panel_layout.addWidget(s)

            panel.setContentLayout(panel_layout)
            self.imu_sliders[imu_name] = {"roll": s_roll, "pitch": s_pitch, "yaw": s_yaw}
            layout_tab_imus.addWidget(panel)

        layout_tab_imus.addStretch()

        # --- TAB 4: Mathematical Equations (LaTeX Matplotlib con fuente más grande y figura debajo exacta) ---
        tab_equations = QWidget()
        layout_tab_eq = QVBoxLayout(tab_equations)
        layout_tab_eq.setContentsMargins(6, 6, 6, 6)
        layout_tab_eq.setSpacing(6)
        
        box_eq = QGroupBox("Fundamentos Matemáticos (IMUs, Cuaterniones & Torques DOF)")
        box_eq_layout = QVBoxLayout(box_eq)
        box_eq_layout.setContentsMargins(4, 4, 4, 4)
        
        self.fig_eq = Figure(figsize=(5.0, 8.2), facecolor="#121212")
        self.canvas_eq = FigureCanvasQTAgg(self.fig_eq)
        box_eq_layout.addWidget(self.canvas_eq)
        
        layout_tab_eq.addWidget(box_eq)

        tab_left.addTab(tab_kinematics, "🤖 Kinematics")
        tab_left.addTab(tab_physics, "⚙️ Physics & Exo")
        tab_left.addTab(tab_imus, "📡 IMU Sensors")
        tab_left.addTab(tab_equations, "📐 Ecuaciones")

        scroll_left = QScrollArea()
        scroll_left.setWidgetResizable(True)
        scroll_left.setWidget(tab_left)

        left_dock.setWidget(scroll_left)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left_dock)

        # ================= CENTER PANEL (3D VISOR CENTRAL) =================
        center_container = QWidget()
        center_layout = QVBoxLayout(center_container)
        center_layout.setContentsMargins(4, 4, 4, 4)

        center_box = QGroupBox("3D CAD Visor & Trajectory Trail (Mouse Orbiting & Scroll Zoom)")
        box_layout = QVBoxLayout(center_box)
        box_layout.setContentsMargins(4, 4, 4, 4)

        self.fig = Figure(figsize=(6, 4.2), facecolor="#000000")
        self.canvas = InteractiveCanvas3D(self.fig, self)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.ax = self.fig.add_subplot(111, projection="3d")
        
        box_layout.addWidget(self.canvas)

        cam_layout = QHBoxLayout()
        self.slider_azim = LabeledSlider("Azim", -180.0, 180.0, 120.0, suffix="°", decimals=0, accent_color="#8b949e")
        self.slider_elev = LabeledSlider("Elev", -90.0, 90.0, 15.0, suffix="°", decimals=0, accent_color="#8b949e")
        self.slider_zoom = LabeledSlider("Zoom", 0.1, 3.0, 1.0, suffix="x", decimals=2, accent_color="#8b949e")
        for s in (self.slider_azim, self.slider_elev, self.slider_zoom):
            s.slider.valueChanged.connect(self.on_camera_slider_changed)
            s.spin.valueChanged.connect(self.on_camera_slider_changed)
            cam_layout.addWidget(s)
        box_layout.addLayout(cam_layout)

        center_layout.addWidget(center_box)
        self.setCentralWidget(center_container)

        # ================= PANEL DERECHO =================
        right_dock = QDockWidget(" Real-Time Analytics & Fatigue Monitor", self)
        right_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)

        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(2, 2, 2, 2)

        box_metrics = QGroupBox("Joint Status & Ergonomic Fatigue Alerts")
        box_metrics_layout = QVBoxLayout(box_metrics)

        self.lbl_angles = QLabel("<b>Angles:</b> <font color='#f85149'>Sh_Flex: 0.0°</font> | <font color='#58a6ff'>Sh_Abd: 0.0°</font> | <font color='#3fb950'>Elbow: 0.0°</font>")
        self.lbl_q_torso = QLabel("<b>Torso q:</b> [1.00, 0.00, 0.00, 0.00]")
        self.lbl_q_upper = QLabel("<b>Upper q:</b> [1.00, 0.00, 0.00, 0.00]")
        self.lbl_q_fore = QLabel("<b>Forearm q:</b> [1.00, 0.00, 0.00, 0.00]")
        
        self.lbl_t_sh_flex = QLabel("<b>Sh. Flexion:</b> Total: 0.00 Nm | Human: 0.00 Nm | Exo: 0.00 Nm")
        self.lbl_t_sh_abd = QLabel("<b>Sh. Abduction:</b> Total: 0.00 Nm | Human: 0.00 Nm | Exo: 0.00 Nm")
        self.lbl_t_elbow = QLabel("<b>Elbow:</b> Total: 0.00 Nm | Human: 0.00 Nm | Exo: 0.00 Nm")

        for lbl in (self.lbl_angles, self.lbl_q_torso, self.lbl_q_upper, self.lbl_q_fore):
            lbl.setStyleSheet("color: #58a6ff; font-size: 11px; background: #080808; padding: 4px; border-radius: 4px; border: 1px solid #262626;")

        box_metrics_layout.addWidget(self.lbl_angles)
        box_metrics_layout.addWidget(self.lbl_q_torso)
        box_metrics_layout.addWidget(self.lbl_q_upper)
        box_metrics_layout.addWidget(self.lbl_q_fore)
        box_metrics_layout.addWidget(self.lbl_t_sh_flex)
        box_metrics_layout.addWidget(self.lbl_t_sh_abd)
        box_metrics_layout.addWidget(self.lbl_t_elbow)

        box_plot = QGroupBox("Torque vs Angle Curves & Human Relief Shading")
        box_plot_layout = QVBoxLayout(box_plot)

        self.fig_torque = Figure(figsize=(4.2, 5.0), facecolor="#121212")
        self.canvas_torque = FigureCanvasQTAgg(self.fig_torque)
        
        self.ax_sh_flex = self.fig_torque.add_subplot(311)
        self.ax_sh_abd = self.fig_torque.add_subplot(312)
        self.ax_elbow = self.fig_torque.add_subplot(313)
        self.fig_torque.tight_layout()
        box_plot_layout.addWidget(self.canvas_torque)
        
        right_layout.addWidget(box_metrics)
        right_layout.addWidget(box_plot)

        scroll_right = QScrollArea()
        scroll_right.setWidgetResizable(True)
        scroll_right.setWidget(right_container)

        right_dock.setWidget(scroll_right)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right_dock)

        self.btn_top.clicked.connect(lambda: self.set_view(90, -90))
        self.btn_side.clicked.connect(lambda: self.set_view(0, 0))
        self.btn_front.clicked.connect(lambda: self.set_view(0, 90))
        self.btn_def_view.clicked.connect(lambda: self.set_view(15, 120))

        self.updating_cam = False

        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self._animation_step)
        self.anim_t = 0.0

        # Timer dedicado para que el halo/brillo de asistencia "lata" en
        # cuanto se activa el exoesqueleto, sin necesitar que el usuario
        # presione Play en la animación de las articulaciones.
        self.exo_pulse_timer = QTimer(self)
        self.exo_pulse_timer.timeout.connect(self._exo_pulse_step)

        self.init_torque_plots()
        self.init_equations_view()
        self.update_all()

    def clear_hand_trail(self):
        self.hand_trail.clear()
        self.update_all()

    def toggle_maximize_restore(self):
        if self.isMaximized():
            self.showNormal()
            self.btn_win_max.setText("🗖")
        else:
            self.showMaximized()
            self.btn_win_max.setText("🗗")

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            self.btn_win_fullscreen.setChecked(False)
        else:
            self.showFullScreen()
            self.btn_win_fullscreen.setChecked(True)

    def exit_fullscreen_only(self):
        # Escape solo sale de pantalla completa; no cierra la ventana.
        if self.isFullScreen():
            self.showNormal()
            self.btn_win_fullscreen.setChecked(False)

    def init_equations_view(self):
        self.fig_eq.clear()
        ax_eq = self.fig_eq.add_subplot(111)
        ax_eq.set_facecolor("#121212")
        ax_eq.axis('off')
        
        # Ecuaciones con fuente LaTeX más grande (fontsize=9.5) e inclusión completa de torques para todo el DOF
        eq_text = (
            r"$\mathbf{1.\ \text{Cinemática\ y\ Cuaterniones\ de\ IMUs}}$" "\n\n"
            r"Matriz de Rotación a Cuaternión $(w, x, y, z)$:" "\n"
            r"$w = \frac{1}{2}\sqrt{1 + R_{xx} + R_{yy} + R_{zz}}$" "\n"
            r"$x = \frac{R_{zy} - R_{yz}}{4w}, \ y = \frac{R_{xz} - R_{zx}}{4w}$" "\n\n"
            r"Cálculo de Rotación Relativa (Hijo/Padre):" "\n"
            r"$R_{\text{rel}} = R_{\text{padre}}^T \cdot R_{\text{hijo}}$" "\n\n"
            r"$\mathbf{2.\ \text{Ángulos\ por\ Articulación}}$" "\n\n"
            r"Codo (Elbow):" "\n"
            r"$\theta_{\text{el}} = \text{atan2}(R_{\text{rel},(2,1)}, R_{\text{rel},(2,2)})$" "\n\n"
            r"Hombro (Flex/Abd desde $R_{\text{torso}}^T R_{\text{upper}}$):" "\n"
            r"$\theta_{\text{sf}} = \arcsin(-R_{\text{rel},(0,2)})$" "\n"
            r"$\theta_{\text{sa}} = \text{atan2}(R_{\text{rel},(1,2)}, R_{\text{rel},(2,2)})$" "\n\n"
            r"$\mathbf{3.\ \text{Cálculo\ de\ Torques\ (DOF\ Completo)}}$" "\n\n"
            r"$\tau_{\text{elbow}} = \left( m_f \frac{L_f}{2} + m_p L_f \right) g \sin(\theta_{\text{el}})$" "\n\n"
            r"$\tau_{\text{sh\_flex}} = \left[ m_u \frac{L_u}{2} + (m_f + m_p) L_u \right] g \sin(\theta_{\text{sf}}) + \tau_{\text{elbow}}$" "\n\n"
            r"$\tau_{\text{sh\_abd}} = \left[ m_u \frac{L_u}{2} + (m_f + m_p) L_u \right] g \cos(\theta_{\text{sf}}) \sin(\theta_{\text{sa}})$" "\n\n"
            r"$\tau_{\text{human}} = \tau_{\text{total}} - \tau_{\text{exo}}$"
        )
        
             
        
        
        ax_eq.text(0.02, 0.98, eq_text, color="#c9d1d9", fontsize=9.5, 
                   verticalalignment='top', horizontalalignment='left',
                   transform=ax_eq.transAxes, family='sans-serif')
        
        self.fig_eq.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
        self.canvas_eq.draw()

    def init_torque_plots(self):
        angles_range = np.linspace(-180, 180, 100)
        angles_rad = np.radians(angles_range)

        g = 9.81
        u_len = self.phys_sliders["upper_arm_len"].value()
        f_len = self.phys_sliders["forearm_len"].value()
        u_mass = self.phys_sliders["upper_arm_mass"].value()
        f_mass = self.phys_sliders["forearm_mass"].value()
        p_mass = self.phys_sliders["payload_mass"].value()

        curve_elbow = (f_mass * g * (f_len / 2.0) + p_mass * g * f_len) * np.sin(angles_rad)
        curve_sf = (u_mass * g * (u_len / 2.0) + (f_mass + p_mass) * g * u_len) * np.sin(angles_rad) + curve_elbow
        curve_sa = (u_mass * g * (u_len / 2.0) + (f_mass + p_mass) * g * u_len) * np.cos(0.0) * np.sin(angles_rad)

        bg_plot = "#121212"

        # Shoulder Flexion
        self.ax_sh_flex.set_facecolor(bg_plot)
        self.line_sf_tot, = self.ax_sh_flex.plot(angles_range, curve_sf, color='#8b949e', linestyle='--', linewidth=1.5, label='Total')
        self.line_sf_hum, = self.ax_sh_flex.plot(angles_range, curve_sf, color='#3fb950', linestyle='-', linewidth=2, label='Human')
        self.line_sf_exo, = self.ax_sh_flex.plot(angles_range, np.zeros_like(angles_range), color='#58a6ff', linestyle='-', linewidth=2, label='Exo')
        self.fill_sf = self.ax_sh_flex.fill_between(angles_range, curve_sf, curve_sf, color='#3fb950', alpha=0.25)
        self.ax_sh_flex.axhline(y=40.0, color='#f85149', linestyle=':', linewidth=1.2, alpha=0.8, label='Fatigue Limit (40Nm)')
        self.marker_sf, = self.ax_sh_flex.plot([0], [0], marker='o', markersize=8, color='#f85149', markeredgecolor='#ffffff', markeredgewidth=1.5, zorder=5)
        self.ax_sh_flex.set_title('Sh. Flexion: Torque & Relief Area', color='#f85149', fontsize=8, fontweight='bold')
        self.ax_sh_flex.set_ylabel('Nm', color='#8b949e', fontsize=7)
        self.ax_sh_flex.tick_params(colors='#8b949e', labelsize=7)
        self.ax_sh_flex.grid(True, color='#262626', linestyle='--', alpha=0.5)
        self.ax_sh_flex.legend(loc='upper right', fontsize=5.5, facecolor='#121212', edgecolor='#262626', labelcolor='#c9d1d9')

        # Shoulder Abduction
        self.ax_sh_abd.set_facecolor(bg_plot)
        self.line_sa_tot, = self.ax_sh_abd.plot(angles_range, curve_sa, color='#8b949e', linestyle='--', linewidth=1.5, label='Total')
        self.line_sa_hum, = self.ax_sh_abd.plot(angles_range, curve_sa, color='#3fb950', linestyle='-', linewidth=2, label='Human')
        self.line_sa_exo, = self.ax_sh_abd.plot(angles_range, np.zeros_like(angles_range), color='#58a6ff', linestyle='-', linewidth=2, label='Exo')
        self.fill_sa = self.ax_sh_abd.fill_between(angles_range, curve_sa, curve_sa, color='#3fb950', alpha=0.25)
        self.ax_sh_abd.axhline(y=30.0, color='#f85149', linestyle=':', linewidth=1.2, alpha=0.8)
        self.marker_sa, = self.ax_sh_abd.plot([0], [0], marker='o', markersize=8, color='#58a6ff', markeredgecolor='#ffffff', markeredgewidth=1.5, zorder=5)
        self.ax_sh_abd.set_title('Sh. Abduction: Torque & Relief Area', color='#58a6ff', fontsize=8, fontweight='bold')
        self.ax_sh_abd.set_ylabel('Nm', color='#8b949e', fontsize=7)
        self.ax_sh_abd.tick_params(colors='#8b949e', labelsize=7)
        self.ax_sh_abd.grid(True, color='#262626', linestyle='--', alpha=0.5)

        # Elbow
        self.ax_elbow.set_facecolor(bg_plot)
        self.line_el_tot, = self.ax_elbow.plot(angles_range, curve_elbow, color='#8b949e', linestyle='--', linewidth=1.5, label='Total')
        self.line_el_hum, = self.ax_elbow.plot(angles_range, curve_elbow, color='#3fb950', linestyle='-', linewidth=2, label='Human')
        self.line_el_exo, = self.ax_elbow.plot(angles_range, np.zeros_like(angles_range), color='#58a6ff', linestyle='-', linewidth=2, label='Exo')
        self.fill_el = self.ax_elbow.fill_between(angles_range, curve_elbow, curve_elbow, color='#3fb950', alpha=0.25)
        self.ax_elbow.axhline(y=25.0, color='#f85149', linestyle=':', linewidth=1.2, alpha=0.8)
        self.marker_el, = self.ax_elbow.plot([0], [0], marker='o', markersize=8, color='#3fb950', markeredgecolor='#ffffff', markeredgewidth=1.5, zorder=5)
        self.ax_elbow.set_title('Elbow: Torque & Relief Area', color='#3fb950', fontsize=8, fontweight='bold')
        self.ax_elbow.set_xlabel('Angle (°)', color='#8b949e', fontsize=7)
        self.ax_elbow.set_ylabel('Nm', color='#8b949e', fontsize=7)
        self.ax_elbow.tick_params(colors='#8b949e', labelsize=7)
        self.ax_elbow.grid(True, color='#262626', linestyle='--', alpha=0.5)

        self.fig_torque.tight_layout()

    def on_exo_unit_changed(self, state):
        is_torque = (state == Qt.CheckState.Checked.value or state == 2)
        if is_torque:
            self.lbl_unit_mode.setText("<b>Torque (Nm)</b>")
            self.lbl_unit_mode.setStyleSheet("color: #3fb950;")
        else:
            self.lbl_unit_mode.setText("<b>Percentage (%)</b>")
            self.lbl_unit_mode.setStyleSheet("color: #58a6ff;")

        for key in ("shoulder_flex_exo", "shoulder_abd_exo", "elbow_exo"):
            s = self.phys_sliders[key]
            if not is_torque:
                s.spin.setMaximum(100.0)
                s.slider.setMaximum(int(100.0 * s.scale))
                s.spin.setSuffix(" %")
            else:
                s.spin.setMaximum(50.0)
                s.slider.setMaximum(int(50.0 * s.scale))
                s.spin.setSuffix(" Nm")
        self.update_all()

    def set_view(self, elev, azim):
        self.updating_cam = True
        self.slider_elev.setValue(elev)
        self.slider_azim.setValue(azim)
        self.slider_zoom.setValue(1.0)
        self.updating_cam = False
        self.update_all()

    def on_camera_slider_changed(self):
        if not self.updating_cam:
            self.update_all()

    def reset_angles(self):
        for name, s in self.sliders.items():
            lo_deg = math.degrees(next(j["lower"] for j in self.base_joints if j["name"] == name))
            hi_deg = math.degrees(next(j["upper"] for j in self.base_joints if j["name"] == name))
            default_deg = max(lo_deg, min(hi_deg, 0.0))
            s.setValue(default_deg)
        self.clear_hand_trail()
        self.update_all()

    ANIM_FREQ_HZ = {"shoulder_flex": 0.070, "shoulder_abd": 0.051, "elbow_flex": 0.093}
    ANIM_PHASE = {"shoulder_flex": 0.0, "shoulder_abd": 1.3, "elbow_flex": 2.6}
    ANIM_INTERVAL_MS = 33

    def toggle_animation(self):
        if self.btn_anim_play.isChecked():
            self.btn_anim_play.setText("⏸ Pause Animation")
            self.btn_anim_play.setStyleSheet("background-color: #d29922; color: #080808; border: none; font-weight: bold;")
            self.lbl_anim_status.setText("Status: Playing…")
            self.anim_timer.start(self.ANIM_INTERVAL_MS)
        else:
            self.btn_anim_play.setText("▶ Play Animation")
            self.btn_anim_play.setStyleSheet("background-color: #238636; color: #ffffff; border: none; font-weight: bold;")
            self.lbl_anim_status.setText("Status: Paused")
            self.anim_timer.stop()

    def stop_animation(self):
        self.anim_timer.stop()
        self.btn_anim_play.setChecked(False)
        self.btn_anim_play.setText("▶ Play Animation")
        self.btn_anim_play.setStyleSheet("background-color: #238636; color: #ffffff; border: none; font-weight: bold;")
        self.lbl_anim_status.setText("Status: Stopped")
        self.anim_t = 0.0
        self.reset_angles()

    def _animation_step(self):
        speed = self.slider_anim_speed.value()
        dt = self.ANIM_INTERVAL_MS / 1000.0
        self.anim_t += dt * speed

        mode = self.combo_anim_mode.currentText()
        active_joints = {
            "Both (Shoulder + Elbow)": ("shoulder_flex", "shoulder_abd", "elbow_flex"),
            "Shoulder only (Flex+Abd)": ("shoulder_flex", "shoulder_abd"),
            "Elbow only": ("elbow_flex",),
        }[mode]

        for name in active_joints:
            if name not in self.sliders:
                continue
            j = next(jj for jj in self.base_joints if jj["name"] == name)
            lo_deg, hi_deg = math.degrees(j["lower"]), math.degrees(j["upper"])
            mid, amp = (lo_deg + hi_deg) / 2.0, (hi_deg - lo_deg) / 2.0
            freq, phase0 = self.ANIM_FREQ_HZ[name], self.ANIM_PHASE[name]
            target_deg = mid + amp * math.sin(2 * math.pi * freq * self.anim_t + phase0)

            widget = self.sliders[name]
            widget.slider.blockSignals(True)
            widget.spin.blockSignals(True)
            widget.spin.setValue(target_deg)
            widget.slider.setValue(int(target_deg * widget.scale))
            widget.slider.blockSignals(False)
            widget.spin.blockSignals(False)

        self.update_all()

    def _exo_pulse_step(self):
        # Solo avanza la fase del pulso y redibuja; no toca los angulos de
        # las articulaciones (a diferencia de _animation_step).
        self.anim_t += self.ANIM_INTERVAL_MS / 1000.0
        self.update_all()

    def get_dynamic_urdf_structure(self):
        links = dict(self.base_links)
        joints = [dict(j) for j in self.base_joints]
        u_len = self.phys_sliders["upper_arm_len"].value()
        f_len = self.phys_sliders["forearm_len"].value()
        p_mass = self.phys_sliders["payload_mass"].value()

        for j in joints:
            if j["name"] == "elbow_flex":
                j["origin_xyz"] = np.array([0.0, 0.0, -u_len])
        
        for name, data in links.items():
            if name == "upper_arm" and data["geometry"]:
                data["geometry"]["length"] = u_len
                links[name]["vis_xyz"] = np.array([0.0, 0.0, -u_len / 2.0])
            elif name == "forearm" and data["geometry"]:
                data["geometry"]["length"] = f_len
                links[name]["vis_xyz"] = np.array([0.0, 0.0, -f_len / 2.0])
            elif name == "hand_payload" and data["geometry"]:
                data["geometry"]["radius"] = 0.025 + p_mass * 0.010

        return links, joints

    def update_all(self):
        angles = {name: math.radians(s.value()) for name, s in self.sliders.items()}
        links, joints = self.get_dynamic_urdf_structure()
        transforms = self.compute_world_transforms(self.root_link, joints, angles)
        
        R_torso = transforms.get("torso", np.eye(4))[:3, :3]
        R_upper = transforms.get("upper_arm", np.eye(4))[:3, :3]
        R_fore = transforms.get("forearm", np.eye(4))[:3, :3]

        if "IMU_Torso" in self.imu_sliders:
            torso_rpy = [math.radians(self.imu_sliders["IMU_Torso"][k].value()) for k in ("roll", "pitch", "yaw")]
            R_torso = R_torso @ rpy_to_matrix(*torso_rpy)
        if "IMU_UpperArm" in self.imu_sliders:
            upper_rpy = [math.radians(self.imu_sliders["IMU_UpperArm"][k].value()) for k in ("roll", "pitch", "yaw")]
            R_upper = R_upper @ rpy_to_matrix(*upper_rpy)
        if "IMU_Forearm" in self.imu_sliders:
            fore_rpy = [math.radians(self.imu_sliders["IMU_Forearm"][k].value()) for k in ("roll", "pitch", "yaw")]
            R_fore = R_fore @ rpy_to_matrix(*fore_rpy)

        q_torso = matrix_to_quaternion(R_torso)
        q_upper = matrix_to_quaternion(R_upper)
        q_fore = matrix_to_quaternion(R_fore)

        self.R_torso, self.R_upper, self.R_fore = R_torso, R_upper, R_fore

        g = 9.81
        u_len = self.phys_sliders["upper_arm_len"].value()
        f_len = self.phys_sliders["forearm_len"].value()
        u_mass = self.phys_sliders["upper_arm_mass"].value()
        f_mass = self.phys_sliders["forearm_mass"].value()
        p_mass = self.phys_sliders["payload_mass"].value()

        sh_flex_deg = self.sliders.get("shoulder_flex").value() if "shoulder_flex" in self.sliders else 0.0
        sh_abd_deg = self.sliders.get("shoulder_abd").value() if "shoulder_abd" in self.sliders else 0.0
        elbow_deg = self.sliders.get("elbow_flex").value() if "elbow_flex" in self.sliders else 0.0

        sh_flex = angles.get("shoulder_flex", 0.0)
        sh_abd = angles.get("shoulder_abd", 0.0)
        elbow_flex = angles.get("elbow_flex", 0.0)

        torque_elbow = (f_mass * g * (f_len / 2.0) + p_mass * g * f_len) * math.sin(elbow_flex)
        torque_sh_flex = (u_mass * g * (u_len / 2.0) + (f_mass + p_mass) * g * u_len) * math.sin(sh_flex) + torque_elbow
        torque_sh_abd = (u_mass * g * (u_len / 2.0) + (f_mass + p_mass) * g * u_len) * math.cos(sh_flex) * math.sin(sh_abd)

        raw_sf_exo = self.phys_sliders["shoulder_flex_exo"].value()
        raw_sa_exo = self.phys_sliders["shoulder_abd_exo"].value()
        raw_el_exo = self.phys_sliders["elbow_exo"].value()
        is_percent = not self.switch_exo_unit.isChecked()

        # El pulso del halo de asistencia necesita que self.anim_t avance.
        # Si la animación de articulaciones ya está corriendo, ese timer ya
        # lo hace (evitamos duplicar); si no, usamos el timer dedicado.
        any_assist_active = (raw_sf_exo > 0 or raw_sa_exo > 0 or raw_el_exo > 0)
        if any_assist_active and not self.anim_timer.isActive():
            if not self.exo_pulse_timer.isActive():
                self.exo_pulse_timer.start(self.ANIM_INTERVAL_MS)
        else:
            if self.exo_pulse_timer.isActive():
                self.exo_pulse_timer.stop()

        if is_percent:
            exo_sf = torque_sh_flex * (raw_sf_exo / 100.0)
            exo_sa = torque_sh_abd * (raw_sa_exo / 100.0)
            exo_el = torque_elbow * (raw_el_exo / 100.0)
        else:
            exo_sf = raw_sf_exo
            exo_sa = raw_sa_exo
            exo_el = raw_el_exo

        hum_sf = torque_sh_flex - exo_sf
        hum_sa = torque_sh_abd - exo_sa
        hum_el = torque_elbow - exo_el

        self.lbl_angles.setText(f"<b>Angles:</b> <font color='#f85149'>Sh_Flex: {sh_flex_deg:.1f}°</font> | <font color='#58a6ff'>Sh_Abd: {sh_abd_deg:.1f}°</font> | <font color='#3fb950'>Elbow: {elbow_deg:.1f}°</font>")
        self.lbl_q_torso.setText(f"<b>Torso q:</b> [{q_torso[0]:.2f}, {q_torso[1]:.2f}, {q_torso[2]:.2f}, {q_torso[3]:.2f}]")
        self.lbl_q_upper.setText(f"<b>Upper q:</b> [{q_upper[0]:.2f}, {q_upper[1]:.2f}, {q_upper[2]:.2f}, {q_upper[3]:.2f}]")
        self.lbl_q_fore.setText(f"<b>Forearm q:</b> [{q_fore[0]:.2f}, {q_fore[1]:.2f}, {q_fore[2]:.2f}, {q_fore[3]:.2f}]")

        sf_alert = abs(hum_sf) > 40.0
        sf_bg = "#2d1618" if sf_alert else "#080808"
        sf_border = "#f85149" if sf_alert else "#3fb950"
        self.lbl_t_sh_flex.setStyleSheet(f"font-size: 11px; font-weight: bold; background: {sf_bg}; padding: 5px; border-radius: 4px; border: 1px solid #262626; border-left: 4px solid {sf_border};")
        self.lbl_t_sh_flex.setText(f"<b>Sh. Flexion:</b> <font color='#8b949e'>Total: {torque_sh_flex:.2f} Nm</font> | <font color='{sf_border}'>Human: {hum_sf:.2f} Nm</font> | <font color='#58a6ff'>Exo: {exo_sf:.2f} Nm</font>")

        sa_alert = abs(hum_sa) > 30.0
        sa_bg = "#2d1618" if sa_alert else "#080808"
        sa_border = "#f85149" if sa_alert else "#3fb950"
        self.lbl_t_sh_abd.setStyleSheet(f"font-size: 11px; font-weight: bold; background: {sa_bg}; padding: 5px; border-radius: 4px; border: 1px solid #262626; border-left: 4px solid {sa_border};")
        self.lbl_t_sh_abd.setText(f"<b>Sh. Abduction:</b> <font color='#8b949e'>Total: {torque_sh_abd:.2f} Nm</font> | <font color='{sa_border}'>Human: {hum_sa:.2f} Nm</font> | <font color='#58a6ff'>Exo: {exo_sa:.2f} Nm</font>")

        el_alert = abs(hum_el) > 25.0
        el_bg = "#2d1618" if el_alert else "#080808"
        el_border = "#f85149" if el_alert else "#3fb950"
        self.lbl_t_elbow.setStyleSheet(f"font-size: 11px; font-weight: bold; background: {el_bg}; padding: 5px; border-radius: 4px; border: 1px solid #262626; border-left: 4px solid {el_border};")
        self.lbl_t_elbow.setText(f"<b>Elbow:</b> <font color='#8b949e'>Total: {torque_elbow:.2f} Nm</font> | <font color='{el_border}'>Human: {hum_el:.2f} Nm</font> | <font color='#58a6ff'>Exo: {exo_el:.2f} Nm</font>")

        angles_range = np.linspace(-180, 180, 100)
        angles_rad = np.radians(angles_range)
        c_el = (f_mass * g * (f_len / 2.0) + p_mass * g * f_len) * np.sin(angles_rad)
        c_sf = (u_mass * g * (u_len / 2.0) + (f_mass + p_mass) * g * u_len) * np.sin(angles_rad) + c_el
        c_sa = (u_mass * g * (u_len / 2.0) + (f_mass + p_mass) * g * u_len) * np.cos(0.0) * np.sin(angles_rad)

        if is_percent:
            sf_ratio = raw_sf_exo / 100.0
            sa_ratio = raw_sa_exo / 100.0
            el_ratio = raw_el_exo / 100.0
            e_sf = c_sf * sf_ratio
            e_sa = c_sa * sa_ratio
            e_el = c_el * el_ratio
        else:
            e_sf = np.full_like(c_sf, raw_sf_exo)
            e_sa = np.full_like(c_sa, raw_sa_exo)
            e_el = np.full_like(c_el, raw_el_exo)

        h_sf = c_sf - e_sf
        h_sa = c_sa - e_sa
        h_el = c_el - e_el

        self.line_sf_tot.set_ydata(c_sf)
        self.line_sf_hum.set_ydata(h_sf)
        self.line_sf_exo.set_ydata(e_sf)
        self.fill_sf.remove()
        self.fill_sf = self.ax_sh_flex.fill_between(angles_range, h_sf, c_sf, color='#3fb950', alpha=0.25)
        self.marker_sf.set_data([sh_flex_deg], [torque_sh_flex])

        self.line_sa_tot.set_ydata(c_sa)
        self.line_sa_hum.set_ydata(h_sa)
        self.line_sa_exo.set_ydata(e_sa)
        self.fill_sa.remove()
        self.fill_sa = self.ax_sh_abd.fill_between(angles_range, h_sa, c_sa, color='#3fb950', alpha=0.25)
        self.marker_sa.set_data([sh_abd_deg], [torque_sh_abd])

        self.line_el_tot.set_ydata(c_el)
        self.line_el_hum.set_ydata(h_el)
        self.line_el_exo.set_ydata(e_el)
        self.fill_el.remove()
        self.fill_el = self.ax_elbow.fill_between(angles_range, h_el, c_el, color='#3fb950', alpha=0.25)
        self.marker_el.set_data([elbow_deg], [torque_elbow])

        for ax in (self.ax_sh_flex, self.ax_sh_abd, self.ax_elbow):
            ax.relim()
            ax.autoscale_view()

        self.canvas_torque.draw()
        self._draw(transforms, links)

    def compute_world_transforms(self, root_link, joints, joint_angles):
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

    def _draw(self, transforms, links_geom):
        ax = self.ax
        ax.clear()

        bg_color = "#000000"
        ax.set_facecolor(bg_color)
        self.fig.patch.set_facecolor(bg_color)

        all_points = []
        segment_endpoints = {}  # link_name -> (p1, p2), para el brillo de asistencia
        LINK_COLORS = {"upper_arm": "#58a6ff", "forearm": "#3fb950"}
        LINK_LABELS = {"upper_arm": None, "forearm": None}
        legend_seen = set()

        def _labeled(key, label):
            if not label or key in legend_seen:
                return None
            legend_seen.add(key)
            return label

        hand_world_pos = None

        for link_name, T_link in transforms.items():
            geom = links_geom.get(link_name, {}).get("geometry")
            if geom is None:
                continue
            vis_xyz = links_geom[link_name]["vis_xyz"]
            vis_rpy = links_geom[link_name]["vis_rpy"]
            T_vis = T_link @ make_transform(vis_xyz, vis_rpy)
            R = T_vis[:3, :3]
            p = T_vis[:3, 3]

            if link_name == "forearm" or link_name == "hand_payload":
                hand_world_pos = p

            if geom["type"] == "cylinder":
                half = geom["length"] / 2.0
                p1 = p + R @ np.array([0, 0, -half])
                p2 = p + R @ np.array([0, 0, half])
                segment_endpoints[link_name] = (p1, p2)
                color = LINK_COLORS.get(link_name, "#57606a")
                label = _labeled(link_name, LINK_LABELS.get(link_name, None))
                ax.plot(*zip(p1, p2), linewidth=max(3, geom["radius"] * 350), solid_capstyle="round",
                        color=color, label=label)
                all_points.extend([p1, p2])

            elif geom["type"] == "sphere":
                ax.scatter(*p, s=max(40, geom["radius"] * 4500), color="#f85149",
                           edgecolor="white", linewidth=0.8, depthshade=True)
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
                label = _labeled("torso", "Torso")
                for i, (a, b) in enumerate(edges):
                    ax.plot(*zip(corners_world[a], corners_world[b]), color="#262626", linewidth=1.2,
                            label=label if i == 0 else None)
                all_points.extend(list(corners_world))

        if all_points:
            pts = np.array(all_points)
            center = pts.mean(axis=0)
            max_range = max(0.3, (pts.max(axis=0) - pts.min(axis=0)).max() * 0.6)
        else:
            center = np.zeros(3)
            max_range = 0.5

        zoom_factor = self.slider_zoom.value()
        final_range = max_range / zoom_factor
        floor_z = center[2] - final_range * 0.95

        if hand_world_pos is not None:
            self.hand_trail.append(hand_world_pos)
            if len(self.hand_trail) > 60:
                self.hand_trail.pop(0)

            if len(self.hand_trail) > 1:
                trail_arr = np.array(self.hand_trail)
                ax.plot(trail_arr[:, 0], trail_arr[:, 1], trail_arr[:, 2],
                        color='#d29922', linestyle=':', linewidth=1.8, alpha=0.85,
                        label=_labeled("hand_trail", "Trajectory Trail"))

            theta_s = np.linspace(0, 2 * np.pi, 20)
            shadow_radius = 0.08
            sx_pts = hand_world_pos[0] + shadow_radius * np.cos(theta_s)
            sy_pts = hand_world_pos[1] + shadow_radius * np.sin(theta_s)
            sz_pts = np.full_like(sx_pts, floor_z + 0.001)
            ax.plot(sx_pts, sy_pts, sz_pts, color="#1f6feb", linewidth=1.5, alpha=0.6)
            ax.scatter(hand_world_pos[0], hand_world_pos[1], floor_z + 0.001, color="#1f6feb", alpha=0.3, s=150)

        # --- Asistencia de exoesqueleto activa: funciona igual en modo %/Nm
        # (se normaliza contra el máximo actual del slider en cada modo) ---
        is_percent_mode = not self.switch_exo_unit.isChecked()
        raw_sf = self.phys_sliders["shoulder_flex_exo"].value()
        raw_sa = self.phys_sliders["shoulder_abd_exo"].value()
        raw_el = self.phys_sliders["elbow_exo"].value()
        norm_max = 100.0 if is_percent_mode else 50.0

        shoulder_frac = max(raw_sf, raw_sa) / norm_max
        elbow_frac = raw_el / norm_max
        shoulder_assisted = shoulder_frac > 0
        elbow_assisted = elbow_frac > 0

        # Pulso tipo "latido": avanza con self.anim_t (30 fps mientras la
        # animación está corriendo; si está pausada, queda fijo en su fase).
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 1.6 * getattr(self, "anim_t", 0.0))
        EXO_GLOW_COLOR = "#ffd60a"

        def draw_assist_glow(link_name, frac):
            """Brillo pulsante a lo largo de TODO el segmento asistido (no solo
            un punto), con intensidad proporcional a la asistencia aplicada."""
            if link_name not in segment_endpoints or frac <= 0:
                return
            p1, p2 = segment_endpoints[link_name]
            intensity = min(1.0, frac)
            base_width = 14 + 26 * intensity
            pulse_width = base_width * (0.7 + 0.6 * pulse)
            alpha_outer = (0.10 + 0.18 * intensity) * (0.6 + 0.4 * pulse)
            alpha_inner = (0.22 + 0.30 * intensity) * (0.6 + 0.4 * pulse)
            label = _labeled("exo_glow", "⚡ Exo Assist Active")
            ax.plot(*zip(p1, p2), color=EXO_GLOW_COLOR, linewidth=pulse_width,
                    alpha=alpha_outer, solid_capstyle="round", zorder=3, label=label)
            ax.plot(*zip(p1, p2), color=EXO_GLOW_COLOR, linewidth=pulse_width * 0.5,
                    alpha=alpha_inner, solid_capstyle="round", zorder=3)

        draw_assist_glow("upper_arm", shoulder_frac)
        draw_assist_glow("forearm", elbow_frac)

        JOINT_PIVOT_COLORS = {
            "upper_arm": ("#f85149", "Shoulder"),
            "forearm": ("#3fb950", "Elbow"),
            "hand_payload": ("#cf222e", None),
        }
        for link_name, T_link in transforms.items():
            p = T_link[:3, 3]
            color, joint_label = JOINT_PIVOT_COLORS.get(link_name, ("#1f2328", None))
            label = _labeled(f"pivot_{color}", "Joint pivot") if joint_label else None
            is_assisted = (link_name == "upper_arm" and shoulder_assisted) or \
                          (link_name == "forearm" and elbow_assisted)
            joint_frac = shoulder_frac if link_name == "upper_arm" else (
                elbow_frac if link_name == "forearm" else 0.0)

            if is_assisted:
                # Halo pulsante en el pivote, ademas del brillo del segmento.
                pulse_size = (260 + 260 * min(1.0, joint_frac)) * (0.75 + 0.5 * pulse)
                ax.scatter(*p, s=pulse_size * 1.7, color=EXO_GLOW_COLOR,
                           alpha=0.10 + 0.10 * pulse, zorder=4, edgecolor="none")
                ax.scatter(*p, s=pulse_size, color=EXO_GLOW_COLOR,
                           alpha=0.22 + 0.18 * pulse, zorder=5, edgecolor="none")

            ax.scatter(*p, s=45 if joint_label else 12, color=color, label=label,
                       edgecolor="white", linewidth=0.8, zorder=6)
            
            if joint_label:
                label_text = f"⚡ {joint_label}" if is_assisted else joint_label
                label_color = "#ffd60a" if is_assisted else "#c9d1d9"
                ax.text(p[0] + 0.015, p[1] + 0.015, p[2] + 0.015, label_text,
                        color=label_color, fontsize=8, fontweight="bold")
            all_points.append(p)

        triad_len = final_range * 0.16
        if hasattr(self, "R_upper"):
            torso_T = transforms.get("torso", np.eye(4))
            upper_T = transforms.get("upper_arm", np.eye(4))
            forearm_T = transforms.get("forearm", np.eye(4))

            torso_imu_pos = torso_T[:3, 3] + np.array([0.0, 0.0, -0.05])
            upper_mid = (upper_T[:3, 3] + transforms.get("forearm", upper_T)[:3, 3]) / 2.0
            forearm_p = forearm_T[:3, 3]
            hand_link = links_geom.get("hand_payload", {})
            hand_T_vis = transforms.get("hand_payload", forearm_T) @ make_transform(
                hand_link.get("vis_xyz", np.zeros(3)), hand_link.get("vis_rpy", np.zeros(3)))
            hand_p = hand_T_vis[:3, 3]
            forearm_mid = (forearm_p + hand_p) / 2.0

            draw_axis_triad(ax, torso_imu_pos, self.R_torso, length=triad_len,
                             label="IMU: Torso", add_legend_labels=True)
            draw_axis_triad(ax, upper_mid, self.R_upper, length=triad_len, label="IMU: Upper Arm")
            draw_axis_triad(ax, forearm_mid, self.R_fore, length=triad_len, label="IMU: Forearm")

        g_origin = np.array([center[0] + final_range * 0.7, center[1] + final_range * 0.7,
                             center[2] + final_range * 0.7])
        g_dir = np.array([0.0, 0.0, -final_range * 0.35])
        ax.quiver(*g_origin, *g_dir, color="#8b949e", linewidth=1.6, arrow_length_ratio=0.25,
                  label="Gravity (g)")
        ax.text(*(g_origin + np.array([0.01, 0, 0.01])), "g", color="#8b949e", fontsize=9, fontweight="bold")

        grid_n = 5
        xs = np.linspace(center[0] - final_range, center[0] + final_range, grid_n)
        ys = np.linspace(center[1] - final_range, center[1] + final_range, grid_n)
        for x in xs:
            ax.plot([x, x], [ys[0], ys[-1]], [floor_z, floor_z], color="#262626", linewidth=0.6, alpha=0.5)
        for y in ys:
            ax.plot([xs[0], xs[-1]], [y, y], [floor_z, floor_z], color="#262626", linewidth=0.6, alpha=0.5)

        ax.set_xlim(center[0] - final_range, center[0] + final_range)
        ax.set_ylim(center[1] - final_range, center[1] + final_range)
        ax.set_zlim(center[2] - final_range, center[2] + final_range)
        ax.set_box_aspect((1, 1, 1))

        ax.set_axis_off()

        elev = self.slider_elev.value()
        azim = self.slider_azim.value()
        ax.view_init(elev=elev, azim=azim)

        legend = ax.legend(
            loc="lower right", 
            bbox_to_anchor=(0.98, 0.05),
            fontsize=8, 
            facecolor="#080808",
            edgecolor="#262626", 
            labelcolor="#c9d1d9", 
            framealpha=0.90,
            handlelength=1.2, 
            handleheight=1.0,
            markerscale=0.55, 
            labelspacing=0.3, 
            borderpad=0.5
        )
        if legend:
            legend.set_zorder(100)

        self.canvas.draw()


def main():
    default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_shoulder_elbow.urdf")
    urdf_path = sys.argv[1] if len(sys.argv) > 1 else default_path
    if not os.path.isfile(urdf_path):
        print(f"ERROR: URDF file not found at: {urdf_path}")
        sys.exit(1)

    app = QApplication(sys.argv)
    window = MainWindow(urdf_path)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()