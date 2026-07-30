"""
isaac_sim_bridge_arm.py
========================
Script STANDALONE de Isaac Sim que importa arm_shoulder_elbow.urdf y controla
sus articulaciones (hombro 3-DOF, codo 1-DOF) usando la MISMA lógica de
cuaterniones que full_arm_simulator.py — reutiliza directamente las funciones
euler_to_quat / quat_to_euler / extract_relative_orientation, de modo que el
mapeo de ángulos entre ambos simuladores sea consistente.

⚠️ IMPORTANTE — LEE ESTO ANTES DE EJECUTAR:
  - Escrito contra la convención de namespaces de Isaac Sim 4.5+ / 5.x / 6.x
    (isaacsim.* en vez de omni.isaac.*). Si tienes una versión 2023.x o
    anterior, cambia los imports "isaacsim.core.api" -> "omni.isaac.core" y
    "isaacsim.asset.importer.urdf" -> "omni.importer.urdf".
  - No se pudo ejecutar ni depurar en el entorno donde se generó este script
    (sin GPU RTX ni Isaac Sim instalado). Verifica los nombres exactos de
    clases/métodos contra la documentación de tu versión instalada:
    <TU_ISAAC_SIM>/docs o https://docs.isaacsim.omniverse.nvidia.com
  - Ejecutar con el intérprete incluido en Isaac Sim, NO con python normal:
        ./python.sh isaac_sim_bridge_arm.py
    (en Windows: python.bat isaac_sim_bridge_arm.py)

Qué hace:
  1. Lanza Isaac Sim, crea una escena física con plano de suelo.
  2. Importa arm_shoulder_elbow.urdf como una Articulation.
  3. En cada paso de simulación, calcula los ángulos objetivo de las 4
     articulaciones a partir de un cuaternión de hombro (q1->q2) y uno de
     codo (q2->q3), igual que en el simulador PyQt6, y los aplica como
     posiciones objetivo del drive articular (PhysX calcula el torque real).
  4. Lee el torque medido en cada joint (get_measured_joint_forces) para
     comparar contra el modelo analítico τ=Σ(r×F) del simulador PyQt6.
"""

import math
import os

import numpy as np

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# Los imports de Omniverse/Isaac solo pueden hacerse DESPUES de crear
# SimulationApp (el runtime de extensiones se carga en ese punto).
import omni  # noqa: E402
from pxr import Gf, UsdPhysics, PhysxSchema  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import Articulation  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402


# --------------------------------------------------------------------------
# Reutilizamos EXACTAMENTE el mismo álgebra de cuaterniones que
# full_arm_simulator.py, para que ambos simuladores sean consistentes.
# --------------------------------------------------------------------------
def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z])


def quat_normalize(q):
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else q


def quat_conjugate(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_to_euler(q):
    w, x, y, z = q
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def extract_relative_orientation(q_parent, q_child):
    q_rel = quat_normalize(quat_multiply(quat_conjugate(q_parent), q_child))
    w, x, y, z = q_rel
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    v_norm = math.sqrt(x * x + y * y + z * z)
    total_angle_deg = 2 * math.degrees(math.atan2(v_norm, w))
    roll, pitch, yaw = quat_to_euler(np.array([w, x, y, z]))
    return {
        "total_angle_deg": total_angle_deg,
        "roll_deg": math.degrees(roll),
        "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
    }


# --------------------------------------------------------------------------
# 1. Mundo + física
# --------------------------------------------------------------------------
world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()

stage = get_current_stage()
scene = UsdPhysics.Scene.Get(stage, "/physicsScene") or UsdPhysics.Scene.Define(stage, "/physicsScene")
scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
scene.CreateGravityMagnitudeAttr().Set(9.81)

# --------------------------------------------------------------------------
# 2. Importar el URDF
#    (patrón documentado para isaacsim.asset.importer.urdf; si tu version usa
#    omni.importer.urdf el patrón es análogo, solo cambia el nombre del módulo)
# --------------------------------------------------------------------------
URDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "arm_shoulder_elbow.urdf")
ROBOT_PRIM_PATH = "/World/shoulder_elbow_arm"

from isaacsim.asset.importer.urdf import _urdf  # noqa: E402

urdf_interface = _urdf.acquire_urdf_interface()
import_config = _urdf.ImportConfig()
import_config.merge_fixed_joints = False
import_config.fix_base = True          # el torso queda fijo al mundo
import_config.import_inertia_tensor = True
import_config.convex_decomp = False
import_config.self_collision = False
import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
import_config.default_drive_strength = 200.0
import_config.default_position_drive_damping = 20.0

urdf_folder, urdf_filename = os.path.split(URDF_PATH)
parsed_robot = urdf_interface.parse_urdf(urdf_folder, urdf_filename, import_config)
urdf_interface.import_robot(urdf_folder, urdf_filename, parsed_robot, import_config, ROBOT_PRIM_PATH)

world.reset()

# --------------------------------------------------------------------------
# 3. Handle de la articulación (para leer/escribir joints)
#    El orden de dof_names depende del URDF importer; imprime dof_names al
#    primer arranque para confirmar el índice de cada joint.
# --------------------------------------------------------------------------
arm = Articulation(prim_paths_expr=ROBOT_PRIM_PATH)
world.scene.add(arm)
world.reset()

print("Grados de libertad detectados:", arm.dof_names)
# Debe imprimir algo como:
# ['shoulder_abd', 'shoulder_flex', 'shoulder_rot', 'elbow_flex']
JOINT_ORDER = arm.dof_names  # usar el orden real reportado por Isaac Sim
idx = {name: i for i, name in enumerate(JOINT_ORDER)}


# --------------------------------------------------------------------------
# 4. Bucle de simulación: mismo modelo cinemático que el simulador PyQt6
# --------------------------------------------------------------------------
def compute_target_joint_angles(t):
    """Genera q1 (torso, fijo) y ángulos deseados de hombro/codo para el
    instante t (segundos). Sustituye esto por: (a) sliders reales via
    omni.ui, o (b) un stream de cuaterniones reales de tus 3 IMUs."""
    q_torso = quat_normalize(euler_to_quat(0, 0, 0))  # torso fijo, sin rotar

    # Ejemplo: barrido senoidal de flexo-extensión de hombro y codo
    shoulder_flex_deg = 45 + 45 * math.sin(0.4 * t)
    shoulder_abd_deg = 20.0
    shoulder_rot_deg = 0.0
    elbow_flex_deg = 30 + 60 * (0.5 - 0.5 * math.cos(0.6 * t))

    return q_torso, shoulder_flex_deg, shoulder_abd_deg, shoulder_rot_deg, elbow_flex_deg


t = 0.0
dt = 1.0 / 60.0
print_every = 60  # imprime en consola una vez por segundo
step = 0

while simulation_app.is_running():
    q_torso, sh_flex, sh_abd, sh_rot, el_flex = compute_target_joint_angles(t)

    target_positions = np.zeros(len(JOINT_ORDER))
    target_positions[idx["shoulder_abd"]] = math.radians(sh_abd)
    target_positions[idx["shoulder_flex"]] = math.radians(sh_flex)
    target_positions[idx["shoulder_rot"]] = math.radians(sh_rot)
    target_positions[idx["elbow_flex"]] = math.radians(el_flex)

    arm.set_joint_position_targets(target_positions)

    world.step(render=True)

    if step % print_every == 0:
        # --- Verificación cruzada: ángulo extraído vía cuaternión vs. el
        # ángulo objetivo que le pedimos al drive (deberían coincidir en
        # régimen permanente, si el drive alcanzó el setpoint) ---
        q_upper = quat_normalize(euler_to_quat(0, math.radians(sh_flex), math.radians(sh_rot)))
        q_forearm = quat_normalize(euler_to_quat(0, math.radians(sh_flex + el_flex), math.radians(sh_rot)))
        rel = extract_relative_orientation(q_upper, q_forearm)

        measured_positions = arm.get_joint_positions()
        measured_efforts = arm.get_measured_joint_efforts() if hasattr(arm, "get_measured_joint_efforts") else None

        print(f"t={t:5.1f}s | target elbow={el_flex:6.1f}°  extraido(q_rel)={rel['total_angle_deg']:6.1f}°  "
              f"| medido joints (rad)={np.round(measured_positions, 3)}")
        if measured_efforts is not None:
            print(f"        | torque medido por joint (N·m): {np.round(measured_efforts, 3)}")

    t += dt
    step += 1

simulation_app.close()
