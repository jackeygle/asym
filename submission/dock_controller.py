"""Geometric pushing controller for the L-block (poses in, pin velocity command out).

Each step the controller picks a contact point on the block outline and a push direction
that move the block towards a waypoint in front of the dock while turning it towards the
dock yaw (a lateral contact offset acts as a lever). The pin first travels to the approach
point behind that contact, then pushes. Once the block is in front of the mouth and roughly
aligned ("staged"), the waypoint becomes a point that slides along the dock axis.

Switches (all used by the presets below):
  dock_aware        approach points inside the dock walls are invalid; transfers that would
                    cross the dock go via an outer dock corner
  stuck_recovery    if the pin has not moved for 7 steps while commanded to, the current contact
                    is banned for 30 steps (unreachable points next to walls / unseen distractors)
  tangent_path      go around the block on the shortest path: line to a tangent point of a
                    circle around the block, arc, line to the approach point
  line_lookahead    while staged, chase a point this far ahead on the dock axis (pure pursuit),
                    so lateral error and yaw converge while the block advances
  deadlock_fix      leave push mode when the pin is not behind the contact; drop a contact
                    after 5 near-zero commands (a fixed point of the controller)
  no_mouth_approach approach points in the dock mouth are invalid (the gap between a staged
                    block and the mouth is narrower than the pin)
  stuck_cmd, push_speed_min, travel_speed   stuck-detector threshold and command speeds
"""

import math

import numpy as np

# Public fixed object dimensions and joint limit, in meters.
BLOCK_WIDTH = 0.036
BLOCK_X_MIN = -0.062285714285714285
BLOCK_X_MAX = 0.09771428571428573
BLOCK_Y_MIN = -0.032285714285714286
BLOCK_Y_MAX = 0.06771428571428573
PIN_LIMIT = 0.295
PIN_RADIUS = 0.022

STAGE_X = 0.155         # staging waypoint distance in front of the dock centre
STAGE_Y = 0.043         # max lateral offset to start the insertion
STAGE_YAW = 0.52        # max yaw error (rad) to start the insertion
YAW_GAIN = 0.005        # lateral contact offset per rad of yaw error
PUSH_SPEED_MAX = 0.55   # pushing command cap
TRAVEL_COST = 0.48      # weight of the pin travel distance in the contact score


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


# Counter-clockwise outline of the two rectangular arms.
a, b = BLOCK_X_MIN, BLOCK_Y_MIN
w = BLOCK_WIDTH
outline = np.array(
    [
        (a, b),
        (BLOCK_X_MAX, b),
        (BLOCK_X_MAX, b + w),
        (a + w, b + w),
        (a + w, BLOCK_Y_MAX),
        (a, BLOCK_Y_MAX),
    ]
)
ends = np.roll(outline, -1, axis=0)
edges = ends - outline
normals = np.column_stack((edges[:, 1], -edges[:, 0]))
normals /= np.linalg.norm(normals, axis=1, keepdims=True)
samples = np.linspace(0.08, 0.92, 7)
points = (outline[:, None, :] + edges[:, None, :] * samples[None, :, None]).reshape(
    -1, 2
)
normals = np.repeat(normals, len(samples), axis=0)
arm_boxes = [(a, BLOCK_X_MAX, b, b + w), (a, a + w, b + w, BLOCK_Y_MAX)]

# Dock walls in the dock frame (x0, x1, y0, y1), derived from asym_dock/scene.py. The mouth faces +x.
DOCK_X_OUT, DOCK_X_IN, DOCK_X_FRONT = -0.09128571428571429, -0.07728571428571429, 0.06571428571428573
DOCK_Y_OUT_LO, DOCK_Y_IN_LO = -0.061285714285714284, -0.047285714285714285
DOCK_Y_IN_HI, DOCK_Y_OUT_HI = 0.08271428571428573, 0.09671428571428572
dock_walls = [
    (DOCK_X_OUT, DOCK_X_IN, DOCK_Y_OUT_LO, DOCK_Y_OUT_HI),  # back
    (DOCK_X_OUT, DOCK_X_FRONT, DOCK_Y_OUT_LO, DOCK_Y_IN_LO),  # bottom side
    (DOCK_X_OUT, DOCK_X_FRONT, DOCK_Y_IN_HI, DOCK_Y_OUT_HI),  # top side
]
SAFE_LIMIT = PIN_LIMIT - 0.012
# Detour circle around the block origin: farthest outline corner (~0.103) + pin radius + 1 cm.
ORBIT_R = float(np.max(np.linalg.norm(outline, axis=1))) + PIN_RADIUS + 0.010


def box_distance(points, box):
    lo = np.array([box[0], box[2]])
    hi = np.array([box[1], box[3]])
    return np.linalg.norm(np.maximum(np.maximum(lo - points, points - hi), 0), axis=-1)


class GeometricController:
    def __init__(self, dock_aware=False, stuck_recovery=False, tangent_path=False, line_lookahead=None,
                 deadlock_fix=False, no_mouth_approach=False, stuck_cmd=0.3, push_speed_min=0.18,
                 travel_speed=0.65):
        self.dock_aware = dock_aware
        self.stuck_recovery = stuck_recovery
        self.tangent_path = tangent_path
        self.line_lookahead = line_lookahead
        self.deadlock_fix = deadlock_fix
        self.no_mouth_approach = no_mouth_approach
        self.stuck_cmd = stuck_cmd
        self.push_speed_min = push_speed_min
        self.travel_speed = travel_speed
        self.reset()

    # ---- dock geometry (world-frame points) ----
    def _dock_clearance(self, pts, dock, D):
        local = (np.atleast_2d(pts) - dock) @ D
        return np.min([box_distance(local, bx) for bx in dock_walls], axis=0)

    def _segment_clear(self, p, q, dock, D, margin):
        seg = p + np.linspace(0.0, 1.0, 12)[:, None] * (q - p)
        return bool(np.min(self._dock_clearance(seg, dock, D)) >= margin)

    def _tangent_plan(self, P, A, side, R, block, dock, D):
        """Shortest pin path from P to A around the disc |x| <= ORBIT_R (block frame) on one side:
        straight to the tangent point, along the circle, then to A. Returns (cost, t0, t1, sweep)."""
        r = ORBIT_R
        rp, ra = float(np.linalg.norm(P)), float(np.linalg.norm(A))
        thP, thA = math.atan2(P[1], P[0]), math.atan2(A[1], A[0])
        t0 = thP + side * math.acos(r / rp) if rp > r else thP
        t1 = thA - side * math.acos(r / ra) if ra > r else thA
        sweep = (side * (t1 - t0)) % (2 * math.pi)
        c0 = r * np.array([math.cos(t0), math.sin(t0)])
        c1 = r * np.array([math.cos(t1), math.sin(t1)])
        th = t0 + side * sweep * np.linspace(0.0, 1.0, 16)
        u = np.linspace(0.0, 1.0, 6)[:, None]
        pts = np.vstack([P + u * (c0 - P), r * np.column_stack((np.cos(th), np.sin(th))), c1 + u * (A - c1)])
        world = pts @ R.T + block
        bad = np.max(np.abs(world), axis=1) > PIN_LIMIT - 0.005
        if self.dock_aware:
            bad |= self._dock_clearance(world, dock, D) < PIN_RADIUS + 0.003
        length = np.linalg.norm(c0 - P) + r * sweep + np.linalg.norm(A - c1)
        return length + 0.05 * float(bad.sum()), t0, t1, sweep

    def _tangent_waypoint(self, P, A, R, block, dock, D):
        plans = {sd: self._tangent_plan(P, A, sd, R, block, dock, D) for sd in (1, -1)}
        best = min(plans, key=lambda sd: plans[sd][0])
        if self.detour_side is not None and plans[self.detour_side][0] <= plans[best][0] + 0.05:
            best = self.detour_side  # hysteresis: do not flip sides on small cost changes
        self.detour_side = best
        _, t0, t1, sweep = plans[best]
        r = ORBIT_R
        rp = float(np.linalg.norm(P))
        if rp > r + 0.015:  # still outside the circle: head for the tangent point (and a bit beyond)
            c0 = r * np.array([math.cos(t0), math.sin(t0)])
            return c0 + best * 0.03 * np.array([-math.sin(t0), math.cos(t0)])
        thP = math.atan2(P[1], P[0])
        remaining = (best * (t1 - thP)) % (2 * math.pi)
        step = 0.055 / r
        if remaining < step:
            return A
        phi = thP + best * step
        return r * np.array([math.cos(phi), math.sin(phi)])

    def _route_around_dock(self, pin, target, dock, D):
        """If the straight pin->target line hits the dock, return an outer dock corner to go via."""
        margin = PIN_RADIUS + 0.003
        if self._segment_clear(pin, target, dock, D, margin):
            return target
        m = PIN_RADIUS + 0.02
        corners_local = np.array([(DOCK_X_OUT - m, DOCK_Y_OUT_LO - m), (DOCK_X_OUT - m, DOCK_Y_OUT_HI + m),
                                  (DOCK_X_FRONT + m, DOCK_Y_OUT_LO - m), (DOCK_X_FRONT + m, DOCK_Y_OUT_HI + m)])
        corners = corners_local @ D.T + dock
        best, best_cost = None, np.inf
        for c in corners:
            if np.linalg.norm(c - pin) < 0.015 or np.max(np.abs(c)) > SAFE_LIMIT:
                continue
            cost = np.linalg.norm(c - pin) + np.linalg.norm(target - c)
            if not self._segment_clear(pin, c, dock, D, margin):
                cost += 1.0
            if cost < best_cost:
                best, best_cost = c, cost
        return target if best is None else best

    def reset(self):
        self.t = 0
        self.pin_hist = []
        self.last_cmd = np.zeros(2)
        self.blacklist = {}
        self.idle_steps = 0
        self.detour_side = None
        self.contact = None
        self.age = 0
        self.pushing = False
        self.staged = False

    def _drop_contact(self):
        self.blacklist[self.contact] = self.t + 30
        self.contact = None
        self.pushing = False
        self.detour_side = None

    def act(self, block, pin, dock, yaw, dock_yaw, in_dock_zone):
        self.t += 1
        if self.stuck_recovery:
            self.pin_hist.append(np.array(pin, dtype=np.float64))
            if len(self.pin_hist) > 7:
                self.pin_hist.pop(0)
            if (len(self.pin_hist) == 7 and np.linalg.norm(self.pin_hist[-1] - self.pin_hist[0]) < 0.006
                    and np.linalg.norm(self.last_cmd) > self.stuck_cmd and self.contact is not None):
                self._drop_contact()
                self.pin_hist = []
        cmd = self._act(block, pin, dock, yaw, dock_yaw, in_dock_zone)
        if self.deadlock_fix and not in_dock_zone:
            self.idle_steps = self.idle_steps + 1 if np.linalg.norm(cmd) < 0.03 else 0
            if self.idle_steps >= 5 and self.contact is not None:  # controller fixed point: drop this contact
                self._drop_contact()
                self.idle_steps = 0
        self.last_cmd = cmd
        return cmd

    def _act(self, block, pin, dock, yaw, dock_yaw, in_dock_zone):
        R = rotation(yaw)
        D = rotation(dock_yaw)
        relative = (block - dock) @ D
        delta_yaw = wrap_angle(dock_yaw - yaw)
        if in_dock_zone:
            return np.zeros(2, dtype=np.float32)

        # The mouth faces local +x. Slide across the front of the mouth before insertion.
        if relative[0] > 0.085 and abs(relative[1]) < STAGE_Y and abs(delta_yaw) < STAGE_YAW:
            self.staged = True
        if abs(relative[1]) > 0.075 or relative[0] < -0.05:
            self.staged = False
        target = np.zeros(2)
        if not self.staged:
            target[0] = STAGE_X
            if relative[0] < 0.065:
                side = 1 if relative[1] >= 0 else -1
                target[1] = side * 0.195
                if relative[0] < -0.04 and abs(relative[1]) < 0.15:
                    target[0] = relative[0]
        if self.staged and self.line_lookahead is not None:
            # Pure pursuit along the insertion axis: lateral error and yaw converge while the block advances.
            target = np.array([max(relative[0] - self.line_lookahead, 0.0), 0.0])
        goal = dock + D @ target
        d = (goal - block) @ R
        distance = np.linalg.norm(d)
        desired = d / max(distance, 0.001)
        # A lateral contact offset relative to the force direction regulates yaw.
        lever = np.clip(delta_yaw * YAW_GAIN / max(distance, 0.04), -0.080, 0.080)
        # Include oblique pushes so a contact near an arm tip can change yaw
        # while still translating toward the waypoint.
        angles = np.linspace(-1.0, 1.0, 11)
        dirs = np.column_stack((np.cos(angles), np.sin(angles))) @ np.array(
            [[desired[0], desired[1]], [-desired[1], desired[0]]]
        )
        moment = (
            points[:, 0, None] * dirs[None, :, 1]
            - points[:, 1, None] * dirs[None, :, 0]
        )
        alignment = -normals @ dirs.T
        candidate_cost = (
            22 * np.abs(moment - lever)
            + 0.40 * (1 - alignment)
            + 5 * np.maximum(0.60 - alignment, 0)
            + 0.6 * angles**2
        )
        direction_indices = np.argmin(candidate_cost, axis=1)
        choice = np.arange(len(points))
        inward = alignment[choice, direction_indices]
        local_pin = (pin - block) @ R
        approaches = points + normals * (PIN_RADIUS + 0.017)
        # Reject approaches inside the other arm, or beyond a pin joint limit.
        clearance = np.minimum(
            box_distance(approaches, arm_boxes[0]),
            box_distance(approaches, arm_boxes[1]),
        )
        world_approach = approaches @ R.T + block
        invalid = (clearance < PIN_RADIUS + 0.004) | (
            np.max(np.abs(world_approach), axis=1) > PIN_LIMIT - 0.001
        )
        if self.dock_aware:
            invalid |= self._dock_clearance(world_approach, dock, D) < PIN_RADIUS + 0.005
        if self.no_mouth_approach:
            la = (world_approach - dock) @ D
            invalid |= ((la[:, 0] > DOCK_X_OUT) & (la[:, 0] < DOCK_X_FRONT + PIN_RADIUS)
                        & (la[:, 1] > DOCK_Y_OUT_LO) & (la[:, 1] < DOCK_Y_OUT_HI))
        scores = (
            candidate_cost[choice, direction_indices]
            + TRAVEL_COST * np.linalg.norm(approaches - local_pin, axis=1)
            + invalid * 4.0
        )
        if self.stuck_recovery and self.blacklist:
            banned = np.array([self.blacklist.get(k, 0) > self.t for k in range(len(points))])
            scores = scores + banned * 4.0
        if (
            self.contact is None
            or self.age >= 7
            or invalid[self.contact]
            or inward[self.contact] < 0.25
        ):
            self.contact = int(np.argmin(scores))
            self.age = 0
        self.age += 1
        i = self.contact
        desired = dirs[direction_indices[i]]
        approach = approaches[i]
        offset = local_pin - points[i]
        near = np.linalg.norm(local_pin - approach) < 0.024
        aligned = abs(offset[0] * desired[1] - offset[1] * desired[0]) < 0.026
        if near or (
            aligned and np.linalg.norm(offset) < 0.050 and np.dot(offset, desired) < 0
        ):
            self.pushing = True
        if not near and (not aligned or np.linalg.norm(offset) > 0.08):
            self.pushing = False
        if self.deadlock_fix and self.pushing and np.dot(offset, desired) > 0.0:
            # The push target assumes the pin is behind the contact; a pin beside or ahead of it
            # can sit exactly on that target and get zero command forever.
            self.pushing = False
        if self.pushing:
            self.detour_side = None
            target_pin = points[i] + normals[i] * PIN_RADIUS + desired * 0.036
        else:
            target_pin = approach
            ray = local_pin + np.linspace(0.12, 0.95, 9)[:, None] * (
                approach - local_pin
            )
            clear = np.minimum(
                box_distance(ray, arm_boxes[0]), box_distance(ray, arm_boxes[1])
            )
            if (
                np.min(clear) < PIN_RADIUS - 0.002
                and np.linalg.norm(approach - local_pin) > 0.045
            ):
                # Go around the block instead of pushing through it.
                if self.tangent_path:
                    target_pin = self._tangent_waypoint(local_pin, approach, R, block, dock, D)
                else:
                    length = max(np.linalg.norm(local_pin), 0.001)
                    side = (
                        np.sign(local_pin[0] * approach[1] - local_pin[1] * approach[0])
                        or 1
                    )
                    tangent = side * np.array([-local_pin[1], local_pin[0]]) / length
                    target_pin = local_pin + tangent * 0.055 + local_pin / length * 0.025
        target_world = target_pin @ R.T + block
        if self.dock_aware and not self.pushing:
            target_world = self._route_around_dock(pin, target_world, dock, D)
        error = target_world - pin
        speed = self.travel_speed if not self.pushing else min(PUSH_SPEED_MAX, self.push_speed_min + distance * 2)
        return (error * min(13.0, speed / max(np.linalg.norm(error), 1e-8))).astype(
            np.float32
        )


# Controllers used to build the final policy:
#   v1, v2 drive the episodes that generate the pose-CNN training images (routes/pose/data.py),
#   v6 is the controller the residual was trained with (routes/residual/env.py),
#   v7 = v6 + no_mouth_approach is the deployed controller (submission/pose_residual.py).
PRESETS = {
    "v1": dict(),
    "v2": dict(dock_aware=True, stuck_recovery=True),
    "v6": dict(dock_aware=True, stuck_recovery=True, tangent_path=True, line_lookahead=0.02, stuck_cmd=0.1,
               deadlock_fix=True, push_speed_min=0.30, travel_speed=0.9),
}
PRESETS["v7"] = dict(PRESETS["v6"], no_mouth_approach=True)
PRESET_V7 = PRESETS["v7"]


def make_controller(name: str) -> GeometricController:
    return GeometricController(**PRESETS[name])
