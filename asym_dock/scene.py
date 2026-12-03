from __future__ import annotations

import math

import numpy as np

ARENA_HALF = 0.32
WALL_THICK = 0.02
WALL_HEIGHT = 0.06
SPAWN_WALL_MARGIN = 0.12

PIN_RADIUS = 0.022
PIN_HEIGHT = 0.045
PIN_MAX_SPEED = 0.65
PIN_FORCE_LIMIT = 8.5
PIN_LAG_TAU = 0.04
PIN_LIMIT = ARENA_HALF - PIN_RADIUS - 0.003

BLOCK_LONG = 0.16
BLOCK_SHORT = 0.10
BLOCK_WIDTH = 0.036
BLOCK_HEIGHT = 0.030
BLOCK_NOMINAL_MASS = 0.35
BLOCK_NOMINAL_INERTIA = np.array([0.00050, 0.00080, 0.00106], dtype=np.float64)

# Exact area centroid of the L-block with corner at (0, 0):
# long arm [0, 0.16] x [0, 0.036], short arm [0, 0.036] x [0.036, 0.10]
_A1 = BLOCK_LONG * BLOCK_WIDTH
_A2 = BLOCK_WIDTH * (BLOCK_SHORT - BLOCK_WIDTH)
_CX = (_A1 * (BLOCK_LONG * 0.5) + _A2 * (BLOCK_WIDTH * 0.5)) / (_A1 + _A2)
_CY = (_A1 * (BLOCK_WIDTH * 0.5) + _A2 * (BLOCK_WIDTH + (BLOCK_SHORT - BLOCK_WIDTH) * 0.5)) / (_A1 + _A2)

LONG_ARM_POS = (BLOCK_LONG * 0.5 - _CX, BLOCK_WIDTH * 0.5 - _CY, BLOCK_HEIGHT * 0.5)
LONG_ARM_HALF = (BLOCK_LONG * 0.5, BLOCK_WIDTH * 0.5, BLOCK_HEIGHT * 0.5)

SHORT_ARM_POS = (
    BLOCK_WIDTH * 0.5 - _CX,
    BLOCK_WIDTH + (BLOCK_SHORT - BLOCK_WIDTH) * 0.5 - _CY,
    BLOCK_HEIGHT * 0.5,
)
SHORT_ARM_HALF = (BLOCK_WIDTH * 0.5, (BLOCK_SHORT - BLOCK_WIDTH) * 0.5, BLOCK_HEIGHT * 0.5)

BLOCK_X_MIN = -_CX
BLOCK_X_MAX = BLOCK_LONG - _CX
BLOCK_Y_MIN = -_CY
BLOCK_Y_MAX = BLOCK_SHORT - _CY
BLOCK_BOUNDING_RADIUS = math.hypot(max(abs(BLOCK_X_MIN), abs(BLOCK_X_MAX)), max(abs(BLOCK_Y_MIN), abs(BLOCK_Y_MAX)))

DOCK_CLEARANCE = 0.015
DOCK_WALL_THICK = 0.014
DOCK_WALL_HEIGHT = 0.025

_DOCK_X_BACK_IN = BLOCK_X_MIN - DOCK_CLEARANCE
_DOCK_X_FRONT = BLOCK_X_MAX - 0.032
_DOCK_Y_BOT_IN = BLOCK_Y_MIN - DOCK_CLEARANCE
_DOCK_Y_TOP_IN = BLOCK_Y_MAX + DOCK_CLEARANCE

DOCK_OUTER_X_MIN = _DOCK_X_BACK_IN - DOCK_WALL_THICK
DOCK_OUTER_X_MAX = _DOCK_X_FRONT
DOCK_OUTER_Y_MIN = _DOCK_Y_BOT_IN - DOCK_WALL_THICK
DOCK_OUTER_Y_MAX = _DOCK_Y_TOP_IN + DOCK_WALL_THICK
DOCK_BOUNDING_RADIUS = math.hypot(
    max(abs(DOCK_OUTER_X_MIN), abs(DOCK_OUTER_X_MAX)),
    max(abs(DOCK_OUTER_Y_MIN), abs(DOCK_OUTER_Y_MAX)),
)

LIGHT_DISTRACTOR_MASS = 0.15
HEAVY_DISTRACTOR_MASS = 2.50
DISTRACTOR_FRICTION = 0.65
DISTRACTOR_BOUNDING_RADIUS = 0.072

CAM_NOMINAL_POS = np.array([0.0, -0.44, 0.94], dtype=np.float64)
CAM_NOMINAL_TARGET = np.array([0.0, 0.0, 0.0], dtype=np.float64)
CAM_NOMINAL_FOVY = 50.0

SIM_DT = 0.002
SUBSTEPS = 25
CONTROL_DT = SIM_DT * SUBSTEPS


def look_at_quat(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    """Compute MuJoCo camera quaternion (w, x, y, z) pointing -Z from cam_pos to target."""
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_axis = cam_pos - target
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return rotmat_to_quat(rot)


def rotmat_to_quat(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    trace = rot[0, 0] + rot[1, 1] + rot[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rot[2, 1] - rot[1, 2]) * s
        y = (rot[0, 2] - rot[2, 0]) * s
        z = (rot[1, 0] - rot[0, 1]) * s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def yaw_to_quat(yaw: float) -> np.ndarray:
    """Convert planar yaw angle (rad) to MuJoCo quaternion (w, x, y, z)."""
    half = 0.5 * yaw
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def quat_to_yaw(quat: np.ndarray) -> float:
    """Extract planar yaw angle in [-pi, pi] from MuJoCo quaternion (w, x, y, z)."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def wrap_angle(angle: float) -> float:
    """Wrap angle into (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def dock_outer_corners(tx: float, ty: float, tyaw: float) -> np.ndarray:
    """Return 4x2 world-frame outer corners of the U-dock footprint."""
    local = np.array(
        [
            [DOCK_OUTER_X_MIN, DOCK_OUTER_Y_MIN],
            [DOCK_OUTER_X_MAX, DOCK_OUTER_Y_MIN],
            [DOCK_OUTER_X_MAX, DOCK_OUTER_Y_MAX],
            [DOCK_OUTER_X_MIN, DOCK_OUTER_Y_MAX],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(tyaw), math.sin(tyaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([tx, ty], dtype=np.float64)


def block_outer_corners(bx: float, by: float, byaw: float) -> np.ndarray:
    """Return 4x2 world-frame outer bounding corners of the target L-block."""
    local = np.array(
        [
            [BLOCK_X_MIN, BLOCK_Y_MIN],
            [BLOCK_X_MAX, BLOCK_Y_MIN],
            [BLOCK_X_MAX, BLOCK_Y_MAX],
            [BLOCK_X_MIN, BLOCK_Y_MAX],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(byaw), math.sin(byaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([bx, by], dtype=np.float64)


def _distractor_xml(index: int) -> str:
    park_x = 4.0 + 0.6 * index
    park_y = 4.0
    if index % 3 == 0:
        # Concave L-shaped distractor
        geoms = (
            f'<geom name="dist_{index}_a" type="box" pos="0.012 -0.010 0.015" '
            f'size="0.052 0.014 0.015" rgba="0.46 0.50 0.56 1" '
            f'friction="{DISTRACTOR_FRICTION} 0.005 0.001" condim="3" mass="0.09"/>'
            f'<geom name="dist_{index}_b" type="box" pos="-0.026 0.024 0.015" '
            f'size="0.014 0.024 0.015" rgba="0.46 0.50 0.56 1" '
            f'friction="{DISTRACTOR_FRICTION} 0.005 0.001" condim="3" mass="0.06"/>'
        )
    elif index % 3 == 1:
        # Concave T-shaped distractor
        geoms = (
            f'<geom name="dist_{index}_a" type="box" pos="0.000 0.020 0.015" '
            f'size="0.052 0.014 0.015" rgba="0.48 0.52 0.48 1" '
            f'friction="{DISTRACTOR_FRICTION} 0.005 0.001" condim="3" mass="0.09"/>'
            f'<geom name="dist_{index}_b" type="box" pos="0.000 -0.018 0.015" '
            f'size="0.014 0.026 0.015" rgba="0.48 0.52 0.48 1" '
            f'friction="{DISTRACTOR_FRICTION} 0.005 0.001" condim="3" mass="0.06"/>'
        )
    else:
        # Mirrored concave L-shaped distractor
        geoms = (
            f'<geom name="dist_{index}_a" type="box" pos="-0.012 -0.010 0.015" '
            f'size="0.050 0.014 0.015" rgba="0.52 0.48 0.46 1" '
            f'friction="{DISTRACTOR_FRICTION} 0.005 0.001" condim="3" mass="0.09"/>'
            f'<geom name="dist_{index}_b" type="box" pos="0.024 0.024 0.015" '
            f'size="0.014 0.024 0.015" rgba="0.52 0.48 0.46 1" '
            f'friction="{DISTRACTOR_FRICTION} 0.005 0.001" condim="3" mass="0.06"/>'
        )

    return f"""
    <geom name="park_shelf_{index}" type="box" pos="{park_x:.2f} {park_y:.2f} -0.02"
          size="0.22 0.22 0.02" rgba="0.2 0.2 0.2 0" contype="1" conaffinity="1"/>
    <body name="distractor_{index}" pos="{park_x:.2f} {park_y:.2f} 0.0">
      <freejoint name="dist_{index}_joint"/>
      <inertial pos="0 0 0.015" mass="{LIGHT_DISTRACTOR_MASS}" diaginertia="0.00020 0.00025 0.00038"/>
      {geoms}
    </body>
    """


def build_scene_xml(max_distractors: int = 2, enable_table_texture: bool = False) -> str:
    """Build MuJoCo MJCF XML for the asym-dock tabletop environment."""
    cam_q = look_at_quat(CAM_NOMINAL_POS, CAM_NOMINAL_TARGET)
    cam_quat_str = f"{cam_q[0]:.6f} {cam_q[1]:.6f} {cam_q[2]:.6f} {cam_q[3]:.6f}"

    ht = DOCK_WALL_THICK * 0.5
    hz = DOCK_WALL_HEIGHT * 0.5
    back_x = _DOCK_X_BACK_IN - ht
    back_y = 0.5 * (_DOCK_Y_BOT_IN + _DOCK_Y_TOP_IN)
    back_hy = 0.5 * (_DOCK_Y_TOP_IN - _DOCK_Y_BOT_IN) + DOCK_WALL_THICK

    side_x = 0.5 * (DOCK_OUTER_X_MIN + DOCK_OUTER_X_MAX)
    side_hx = 0.5 * (DOCK_OUTER_X_MAX - DOCK_OUTER_X_MIN)
    bot_y = _DOCK_Y_BOT_IN - ht
    top_y = _DOCK_Y_TOP_IN + ht

    wall_outer = ARENA_HALF + WALL_THICK * 0.5
    wall_span = ARENA_HALF + WALL_THICK
    wall_z = WALL_HEIGHT * 0.5

    asset_block = ""
    table_mat_attr = 'rgba="0.86 0.85 0.82 1"'
    if enable_table_texture:
        asset_block = """
  <asset>
    <texture name="table_tex" type="2d" builtin="flat" width="256" height="256" rgb1="0.86 0.85 0.82"/>
    <material name="table_mat" texture="table_tex" texrepeat="1 1" reflectance="0.02" specular="0.08" shininess="0.1"/>
  </asset>
"""
        table_mat_attr = 'material="table_mat" rgba="1 1 1 1"'

    distractors_xml = "\n".join(_distractor_xml(i) for i in range(max_distractors))

    # Orientation chevron just outside the +x open mouth, pointing into the pocket (-x)
    chev_x = BLOCK_X_MAX + 0.024
    chev_y = 0.5 * (_DOCK_Y_BOT_IN + _DOCK_Y_TOP_IN)

    return f"""<mujoco model="asym_dock">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="30" noslip_iterations="5"/>
  <visual>
    <global offwidth="128" offheight="128"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
    <quality shadowsize="1024"/>
  </visual>
  {asset_block}
  <worldbody>
    <light name="key_light" directional="true" pos="0.35 -0.45 1.35" dir="-0.25 0.30 -1.0"
           diffuse="0.72 0.72 0.70" specular="0.12 0.12 0.12" castshadow="true"/>
    <light name="fill_light" directional="true" pos="-0.55 0.40 1.10" dir="0.40 -0.30 -1.0"
           diffuse="0.24 0.25 0.27" specular="0.0 0.0 0.0" castshadow="false"/>

    <camera name="overhead" pos="{CAM_NOMINAL_POS[0]:.4f} {CAM_NOMINAL_POS[1]:.4f} {CAM_NOMINAL_POS[2]:.4f}"
            quat="{cam_quat_str}" fovy="{CAM_NOMINAL_FOVY:.2f}"/>

    <!-- Tabletop surface at z = 0 -->
    <geom name="tabletop" type="box" pos="0 0 -0.02" size="{wall_span:.4f} {wall_span:.4f} 0.02"
          {table_mat_attr} friction="0.001 0.001 0.0005" condim="3"/>

    <!-- Tall 0.06 m boundary walls around [-0.32, 0.32]^2 -->
    <geom name="wall_north" type="box" pos="0 {wall_outer:.4f} {wall_z:.4f}"
          size="{wall_span:.4f} {WALL_THICK * 0.5:.4f} {wall_z:.4f}" rgba="0.18 0.20 0.24 1"
          friction="0.15 0.005 0.001" condim="3"/>
    <geom name="wall_south" type="box" pos="0 {-wall_outer:.4f} {wall_z:.4f}"
          size="{wall_span:.4f} {WALL_THICK * 0.5:.4f} {wall_z:.4f}" rgba="0.18 0.20 0.24 1"
          friction="0.15 0.005 0.001" condim="3"/>
    <geom name="wall_east" type="box" pos="{wall_outer:.4f} 0 {wall_z:.4f}"
          size="{WALL_THICK * 0.5:.4f} {wall_span:.4f} {wall_z:.4f}" rgba="0.18 0.20 0.24 1"
          friction="0.15 0.005 0.001" condim="3"/>
    <geom name="wall_west" type="box" pos="{-wall_outer:.4f} 0 {wall_z:.4f}"
          size="{WALL_THICK * 0.5:.4f} {wall_span:.4f} {wall_z:.4f}" rgba="0.18 0.20 0.24 1"
          friction="0.15 0.005 0.001" condim="3"/>

    <!-- Movable 3-sided U-shaped dock pocket (mocap) -->
    <body name="dock" mocap="true" pos="0 0 0">
      <geom name="dock_back" type="box" pos="{back_x:.5f} {back_y:.5f} {hz:.5f}"
            size="{ht:.5f} {back_hy:.5f} {hz:.5f}" rgba="0.14 0.44 0.36 1"
            friction="0.15 0.005 0.001" condim="3"/>
      <geom name="dock_bot" type="box" pos="{side_x:.5f} {bot_y:.5f} {hz:.5f}"
            size="{side_hx:.5f} {ht:.5f} {hz:.5f}" rgba="0.14 0.44 0.36 1"
            friction="0.15 0.005 0.001" condim="3"/>
      <geom name="dock_top" type="box" pos="{side_x:.5f} {top_y:.5f} {hz:.5f}"
            size="{side_hx:.5f} {ht:.5f} {hz:.5f}" rgba="0.14 0.44 0.36 1"
            friction="0.15 0.005 0.001" condim="3"/>

      <!-- Floor target silhouette + short-arm orientation marker -->
      <geom name="dock_floor_long" type="box" pos="{LONG_ARM_POS[0]:.5f} {LONG_ARM_POS[1]:.5f} 0.0008"
            size="{LONG_ARM_HALF[0]:.5f} {LONG_ARM_HALF[1]:.5f} 0.0008"
            rgba="0.22 0.68 0.52 0.75" contype="0" conaffinity="0"/>
      <geom name="dock_floor_short" type="box" pos="{SHORT_ARM_POS[0]:.5f} {SHORT_ARM_POS[1]:.5f} 0.0008"
            size="{SHORT_ARM_HALF[0]:.5f} {SHORT_ARM_HALF[1]:.5f} 0.0008"
            rgba="0.22 0.68 0.52 0.75" contype="0" conaffinity="0"/>
      <geom name="dock_floor_stripe" type="box" pos="{SHORT_ARM_POS[0]:.5f} {SHORT_ARM_POS[1] + 0.017:.5f} 0.0020"
            size="{SHORT_ARM_HALF[0] - 0.002:.5f} 0.013 0.0005"
            rgba="0.98 0.82 0.14 1" contype="0" conaffinity="0"/>

      <!-- Mouth chevron pointing into pocket (-x) -->
      <geom name="dock_chev_top" type="box" pos="{chev_x:.5f} {chev_y + 0.013:.5f} 0.0012"
            euler="0 0 0.65" size="0.020 0.005 0.0008"
            rgba="0.10 0.62 0.44 0.95" contype="0" conaffinity="0"/>
      <geom name="dock_chev_bot" type="box" pos="{chev_x:.5f} {chev_y - 0.013:.5f} 0.0012"
            euler="0 0 -0.65" size="0.020 0.005 0.0008"
            rgba="0.10 0.62 0.44 0.95" contype="0" conaffinity="0"/>
    </body>

    <!-- Asymmetric L-shaped target block -->
    <body name="target_block" pos="0 0 0">
      <freejoint name="target_joint"/>
      <inertial pos="0 0 0.015" mass="{BLOCK_NOMINAL_MASS}"
                diaginertia="{BLOCK_NOMINAL_INERTIA[0]} {BLOCK_NOMINAL_INERTIA[1]} {BLOCK_NOMINAL_INERTIA[2]}"/>
      <geom name="block_long" type="box" pos="{LONG_ARM_POS[0]:.5f} {LONG_ARM_POS[1]:.5f} {LONG_ARM_POS[2]:.5f}"
            size="{LONG_ARM_HALF[0]:.5f} {LONG_ARM_HALF[1]:.5f} {LONG_ARM_HALF[2]:.5f}"
            rgba="0.82 0.24 0.18 1" friction="0.40 0.005 0.001" condim="3"/>
      <geom name="block_short" type="box" pos="{SHORT_ARM_POS[0]:.5f} {SHORT_ARM_POS[1]:.5f} {SHORT_ARM_POS[2]:.5f}"
            size="{SHORT_ARM_HALF[0]:.5f} {SHORT_ARM_HALF[1]:.5f} {SHORT_ARM_HALF[2]:.5f}"
            rgba="0.82 0.24 0.18 1" friction="0.40 0.005 0.001" condim="3"/>
      <geom name="block_stripe" type="box" pos="{SHORT_ARM_POS[0]:.5f} {SHORT_ARM_POS[1] + 0.017:.5f} {BLOCK_HEIGHT + 0.0006:.5f}"
            size="{SHORT_ARM_HALF[0] - 0.001:.5f} 0.014 0.0008"
            rgba="0.98 0.84 0.16 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Short cylindrical push-pin end-effector -->
    <body name="ee" pos="0 0 0">
      <joint name="ee_x" type="slide" axis="1 0 0" range="{-PIN_LIMIT:.4f} {PIN_LIMIT:.4f}" damping="0.2"/>
      <joint name="ee_y" type="slide" axis="0 1 0" range="{-PIN_LIMIT:.4f} {PIN_LIMIT:.4f}" damping="0.2"/>
      <inertial pos="0 0 0.0265" mass="0.15" diaginertia="0.00005 0.00005 0.00004"/>
      <geom name="ee_pin" type="cylinder" pos="0 0 {0.004 + PIN_HEIGHT * 0.5:.5f}"
            size="{PIN_RADIUS:.4f} {PIN_HEIGHT * 0.5:.5f}" rgba="0.14 0.45 0.88 1"
            friction="0.32 0.005 0.001" condim="3"/>
      <geom name="ee_cap" type="cylinder" pos="0 0 {0.004 + PIN_HEIGHT + 0.0006:.5f}"
            size="0.011 0.0008" rgba="0.95 0.97 1.0 1" contype="0" conaffinity="0"/>
    </body>

    {distractors_xml}
  </worldbody>

  <actuator>
    <velocity name="act_vx" joint="ee_x" kv="120" forcerange="{-PIN_FORCE_LIMIT:.2f} {PIN_FORCE_LIMIT:.2f}"/>
    <velocity name="act_vy" joint="ee_y" kv="120" forcerange="{-PIN_FORCE_LIMIT:.2f} {PIN_FORCE_LIMIT:.2f}"/>
  </actuator>
</mujoco>
"""
