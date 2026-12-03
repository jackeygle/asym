"""Phase-based docking with explicit L-shape contacts and collision-free pin travel.

The only inputs are LandmarkPolicy's estimated object/dock poses and proprioception.
Geometry is fixed benchmark geometry, not episode-specific privileged information.
"""
import numpy as np
from submission.controller import unit
from submission.geometry import Rectangle, rotation, path, clear, free, escape
from submission.recovery import WaypointRecoveryController

# The two rectangles and exposed polygon edges are relative to the area centroid.
CX, CY = .06228571428571429, .032285714285714286
POLYGON = np.array([[0,0],[.16,0],[.16,.036],[.036,.036],[.036,.10],[0,.10]]) - [CX,CY]
BLOCK_BOXES = [([.08-CX,.018-CY],[.08,.018]),
               ([.018-CX,.068-CY],[.018,.032])]
DOCK_BOXES = [([-.0842857143,.0177142857],[.007,.079]),
              ([-.0127857143,-.0542857143],[.0785,.007]),
              ([-.0127857143,.0897142857],[.0785,.007])]
PIN_RADIUS = .022


def dock_obstacles(info, padding):
    r = rotation(info['target_yaw'])
    return [Rectangle(info['target_pos'] + np.asarray(c) @ r.T,
                      np.asarray(h) + padding, info['target_yaw']) for c,h in DOCK_BOXES]


def block_obstacles(info, padding):
    r = rotation(info['block_yaw'])
    return [Rectangle(info['block_pos'] + np.asarray(c) @ r.T,
                      np.asarray(h) + padding, info['block_yaw']) for c,h in BLOCK_BOXES]


class PlannedController:
    def __init__(self, preserve_front=True):
        self.phase = 'route'
        self.side = None
        self.contact = None
        self.pushing = False
        self.previous = None
        self.stall = 0
        self.repositions = 0
        self.goal = None
        self.pin_goal = None
        self.route = []
        self.contact_age = 0
        self.side_clearance = None
        self.front_clearance = None
        self.previous_pin = None
        self.pin_stall = 0
        self.last_action = np.zeros(2)
        self.rejected = []
        self.preserve_front = preserve_front
        self.front_control = None
        self.initialized = False

    def block_valid(self, point, yaw):
        footprint = POLYGON @ rotation(yaw).T + point
        return np.max(np.abs(footprint)) < .313

    def waypoint(self, info):
        pos, dock = info['block_pos'], info['target_pos']
        r = rotation(info['target_yaw'])
        local = (pos-dock) @ r
        relative = POLYGON @ rotation(info['block_yaw']-info['target_yaw']).T
        low, high = relative.min(0), relative.max(0)
        # Whole dock envelope, expanded by the current oriented footprint.
        lower = np.array([-.0912857143,-.0612857143]) - high - .006
        upper = np.array([.0657142857,.0967142857]) - low + .006
        envelope = Rectangle(dock + (lower+upper)/2 @ r.T,
                             (upper-lower)/2, info['target_yaw'])
        yaw_error = np.arctan2(np.sin(info['target_yaw']-info['block_yaw']),
                              np.cos(info['target_yaw']-info['block_yaw']))
        # Latch geometric route stages. Recomputing a different corner whenever
        # the object rotates causes repeated lateral retreats at the front edge.
        if self.side is None:
            choices = []
            for sign in (-1, 1):
                side = min(-.155,lower[1]-.010) if sign < 0 else max(.190,upper[1]+.010)
                front = max(.155,upper[0]+.015)
                points = [dock+np.array([local[0], side])@r.T,
                          dock+np.array([front, side])@r.T]
                if all(self.block_valid(p, info['block_yaw']) for p in points):
                    choices.append((abs(side-local[1]), sign, side, front))
            if choices:
                _, self.side, self.side_clearance, self.front_clearance = min(choices)
            else:
                self.side = -1 if local[1] < 0 else 1
                self.side_clearance = (lower[1]-.010 if self.side<0 else upper[1]+.010)
                self.front_clearance = upper[0]+.018
            self.phase = 'align' if local[0] > upper[0]+.005 else 'clear_side'
        if self.phase == 'clear_side':
            if self.side * (local[1]-self.side_clearance) > -.012:
                self.phase = 'advance'
            else:
                return dock+np.array([local[0],self.side_clearance])@r.T
        if self.phase == 'advance':
            if local[0] >= self.front_clearance-.015:
                self.phase = 'align'
            else:
                return dock+np.array([self.front_clearance,self.side_clearance])@r.T
        if self.phase == 'insert':
            if abs(local[1]) > .045 or abs(yaw_error) > .40:
                self.phase = 'align'
            else:
                return dock
        if self.phase == 'align' or local[0] > upper[0]-.018:
            if abs(local[1]) < .017 and abs(yaw_error) < .20:
                self.phase = 'insert'
                return dock
            self.phase = 'align'
            front = max(.13, upper[0]+.012)
            goal = dock + np.array([front, 0.]) @ r.T
            if self.block_valid(goal, info['block_yaw']):
                return goal
        self.phase = 'route'
        # Choose a side once. Compute paths around both sides, respecting the table
        # and the full object footprint; do not clip an unreachable waypoint.
        candidates = []
        for sign in (-1,1):
            if self.side is not None and sign != self.side:
                continue
            side = lower[1]-.015 if sign < 0 else upper[1]+.015
            front = max(.13, upper[0]+.014)
            goals = [dock + np.array([front,0.]) @ r.T,
                     dock + np.array([front,side]) @ r.T]
            valid = lambda p: self.block_valid(p, info['block_yaw'])
            if envelope.contains(pos):
                # Already close to a wall: leave laterally before attempting to
                # pass the front edge. The choice remains fixed during recovery.
                goal = dock + np.array([local[0], side]) @ r.T
                if valid(goal):
                    candidates.append((np.linalg.norm(goal-pos), sign, [pos,goal]))
            else:
                for goal in goals:
                    route = path(pos, goal, [envelope], valid)
                    if route:
                        length = sum(np.linalg.norm(b-a) for a,b in zip(route,route[1:]))
                        candidates.append((length,sign,route))
                        break
        if candidates:
            _, self.side, self.route = min(candidates, key=lambda c:c[0])
            return self.route[1]
        # No translational route at this orientation: move away from the table
        # boundary so rotation/recontact can become possible.
        self.route = []
        return pos + .06 * unit(-pos)

    def select_contact(self, info, direction, yaw_error, walls):
        pos, pin = info['block_pos'], info['ee_pos']
        r = rotation(info['block_yaw'])
        normal = np.array([-direction[1],direction[0]])
        desired_offset = -.045*np.tanh(2.5*yaw_error)
        travel_obstacles = walls + block_obstacles(info, PIN_RADIUS+.002)
        candidates = []
        for edge in range(len(POLYGON)):
            a, b = POLYGON[edge], POLYGON[(edge+1)%len(POLYGON)]
            tangent = unit(b-a)
            outward = np.array([tangent[1],-tangent[0]]) @ r.T
            inward = -outward
            alignment = inward @ direction
            if alignment < .45:
                continue
            force = inward
            contact_normal = np.array([-force[1], force[0]])
            a_world = a @ r.T
            edge_world = (b-a) @ r.T
            span = edge_world @ contact_normal
            desired_fraction = np.clip((desired_offset-a_world@contact_normal)/span,.08,.92) if abs(span)>1e-8 else .5
            for fraction in (float(desired_fraction), .2, .5, .8):
                surface = (a+(b-a)*fraction) @ r.T + pos
                contact = surface - force*(PIN_RADIUS+.001)
                approach = contact - .019*force
                if not free(approach, travel_obstacles):
                    continue
                if not clear(contact, contact+.022*force, walls):
                    continue
                # The L concavity can occlude another edge. Validate the entire
                # approach against both arms, not merely the selected face.
                if any(o.contains(contact) for o in block_obstacles(info, PIN_RADIUS-.001)):
                    continue
                score = 2.5*abs((surface-pos)@contact_normal-desired_offset) + .18*(1-alignment)
                score += .28*np.linalg.norm(approach-pin)
                if self.contact is not None and self.contact[0] == edge:
                    score -= .045
                if any(old_edge == edge and abs(old_fraction-fraction)<.26
                       for old_edge,old_fraction in self.rejected):
                    score += 1.
                candidates.append((score, edge, fraction, contact, approach, force))
        if not candidates:
            return None
        return min(candidates, key=lambda c:c[0])

    def act(self, info):
        action = self._act(info)
        self.last_action = action.copy()
        return action

    def _act(self, info):
        if not self.initialized:
            front = (info['block_pos']-info['target_pos']) @ rotation(info['target_yaw'])[:,0]
            if self.preserve_front and front >= 0:
                self.front_control = WaypointRecoveryController()
            self.initialized = True
        if self.front_control is not None:
            self.phase = 'existing_front'
            return self.front_control.act(info)
        if info['in_dock_zone']:
            return np.zeros(2)
        pos, pin = info['block_pos'], info['ee_pos']
        if self.previous_pin is not None:
            self.pin_stall = self.pin_stall+1 if np.linalg.norm(pin-self.previous_pin)<.0006 and np.linalg.norm(self.last_action)>.12 else 0
        self.previous_pin = pin.copy()
        if self.pin_stall >= 7 and self.contact is not None:
            self.rejected.append(self.contact)
            self.rejected = self.rejected[-3:]
            self.contact = None
            self.pushing = False
            self.pin_stall = 0
            self.repositions += 1
        self.goal = self.waypoint(info)
        direction = unit(self.goal-pos)
        if np.linalg.norm(self.goal-pos) < .018:
            direction = -rotation(info['target_yaw'])[:,0]
        yaw_error = np.arctan2(np.sin(info['target_yaw']-info['block_yaw']),
                              np.cos(info['target_yaw']-info['block_yaw']))
        walls = dock_obstacles(info, PIN_RADIUS+.002)
        obstacles = walls + block_obstacles(info, PIN_RADIUS+.002)
        if self.previous is not None:
            self.stall = self.stall+1 if np.linalg.norm(pos-self.previous)<.0004 and self.pushing else 0
        self.previous = pos.copy()
        self.contact_age += 1
        if self.stall >= 14 or self.contact_age > 35:
            self.contact = None
            self.pushing = False
            self.stall = 0
            self.contact_age = 0
            self.repositions += 1
        # Hold a contact face while pushing; re-evaluate its world position as the
        # object moves. Never carry a stale world-frame contact into a new push.
        choice = self.select_contact(info, direction, yaw_error, walls)
        if choice is None:
            self.pushing = False
            self.contact = None
            retreat = escape(pin, obstacles)
            self.pin_goal = retreat if retreat is not None else pin
            return np.clip(8*(self.pin_goal-pin),-.6,.6)
        _, edge, fraction, contact, approach, direction = choice
        if self.contact is None or self.contact[0] != edge:
            self.pushing = False
        self.contact = (edge,fraction)
        error = pin-contact
        cross = abs(error @ np.array([-direction[1],direction[0]]))
        along = error @ direction
        if cross < .018 and -.040 < along < .018:
            self.pushing = True
        if cross > .028 or along > .035:
            self.pushing = False
        if self.pushing:
            aim = contact + .035*direction
            if not clear(pin, aim, walls):
                self.pushing = False
            else:
                self.pin_goal = aim
                speed = .55 if self.phase == 'insert' else .8
                return np.clip(10*(aim-pin),-speed,speed)
        route = path(pin, approach, obstacles)
        if route is None:
            retreat = escape(pin, obstacles)
            self.pin_goal = retreat if retreat is not None else pin
            return np.clip(10*(self.pin_goal-pin),-.7,.7)
        aim = route[1]
        # Once the precontact pose is reached, close the gap along the selected face.
        if np.linalg.norm(pin-approach) < .009:
            aim = contact + .008*direction
        self.pin_goal = aim
        return np.clip(12*(aim-pin),-.85,.85)
