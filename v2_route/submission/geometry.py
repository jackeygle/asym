"""Small planar visibility planner; no simulator state is needed at deployment."""
import heapq
import numpy as np


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


class Rectangle:
    def __init__(self, center, half, yaw=0.):
        self.center = np.asarray(center, dtype=float)
        self.half = np.asarray(half, dtype=float)
        self.rotation = rotation(yaw)

    def local(self, point):
        return (np.asarray(point) - self.center) @ self.rotation

    def contains(self, point, epsilon=1e-8):
        return bool(np.all(np.abs(self.local(point)) < self.half - epsilon))

    def corners(self, margin=.001):
        return np.array([[-1,-1],[-1,1],[1,-1],[1,1]]) * (self.half + margin) @ self.rotation.T + self.center

    def intersects(self, start, end):
        """Whether the segment enters the open rectangle (slab intersection)."""
        p, q = self.local(start), self.local(end)
        d = q - p
        moving = np.abs(d) > 1e-10
        if np.any(~moving & (np.abs(p) >= self.half - 1e-8)):
            return False
        lo = np.full(2, -np.inf)
        hi = np.full(2, np.inf)
        a = (-self.half[moving] - p[moving]) / d[moving]
        b = (self.half[moving] - p[moving]) / d[moving]
        lo[moving], hi[moving] = np.minimum(a,b), np.maximum(a,b)
        return max(0., float(lo.max())) < min(1., float(hi.min())) - 1e-8


def free(point, obstacles, limit=.294):
    return np.max(np.abs(point)) <= limit and not any(o.contains(point) for o in obstacles)


def clear(start, end, obstacles):
    return not any(o.intersects(start, end) for o in obstacles)


def path(start, goal, obstacles, valid=None):
    """Shortest visibility path inside a convex workspace, or None.

    Inputs must be outside obstacles. Corner padding prevents numerical grazing.
    """
    start, goal = np.asarray(start), np.asarray(goal)
    valid = valid or (lambda p: np.max(np.abs(p)) <= .294)
    if not valid(goal) or any(o.contains(goal) for o in obstacles):
        return None
    if clear(start, goal, obstacles):
        return [start, goal]
    nodes = [start, goal]
    nodes.extend(p for o in obstacles for p in o.corners()
                 if valid(p) and not any(b.contains(p) for b in obstacles))
    distances = [np.inf] * len(nodes)
    distances[0] = 0.
    previous = {}
    queue = [(0., 0)]
    visited = set()
    while queue:
        distance, u = heapq.heappop(queue)
        if u in visited:
            continue
        if u == 1:
            indices = [1]
            while indices[-1] != 0:
                indices.append(previous[indices[-1]])
            return [nodes[n] for n in indices[::-1]]
        visited.add(u)
        for v in range(1, len(nodes)):
            if v in visited or not clear(nodes[u], nodes[v], obstacles):
                continue
            candidate = distance + float(np.linalg.norm(nodes[v] - nodes[u]))
            if candidate < distances[v]:
                distances[v] = candidate
                previous[v] = u
                heapq.heappush(queue, (candidate, v))
    return None


def escape(start, obstacles, valid=None):
    """Exit conservative padding before planning; never invent a path through a wall."""
    valid = valid or (lambda p: np.max(np.abs(p)) <= .294)
    containing = [o for o in obstacles if o.contains(start)]
    candidates = []
    for obstacle in containing:
        local = obstacle.local(start)
        for axis in (0,1):
            for sign in (-1,1):
                point = local.copy()
                point[axis] = sign * (obstacle.half[axis] + .003)
                point = point @ obstacle.rotation.T + obstacle.center
                if valid(point) and not any(o.contains(point) for o in obstacles):
                    # Permit leaving the inflated obstacle only; other walls still block.
                    others = [o for o in obstacles if o not in containing]
                    if clear(start, point, others):
                        candidates.append(point)
    return min(candidates, key=lambda p: np.linalg.norm(p-start)) if candidates else None
