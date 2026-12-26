"""CPU path checks and fallback planning from a map and current XY observations."""
import heapq
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import yaml

from perception.approach import ApproachMap


def _xy(points):
    if points is None:
        return np.empty((0, 2))
    data = np.asarray(points, dtype=float)
    if not data.size:
        return np.empty((0, 2))
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("Expected a sequence of planar points")
    return data[:, :2]


def _near(path, points, radius):
    """Exact point-to-polyline test. Cull distant points in small segment groups."""
    if not len(path) or not len(points):
        return False
    if len(path) == 1:
        return bool(np.any(np.linalg.norm(points - path[0], axis=1) <= radius))
    x, y = points.T
    for first in range(0, len(path)-1, 16):
        part = path[first:first+17]
        left, bottom = part.min(axis=0) - radius
        right, top = part.max(axis=0) + radius
        local = points[(x >= left) & (x <= right) & (y >= bottom) & (y <= top)]
        if not len(local):
            continue
        vx, vy = np.diff(part, axis=0).T
        dx, dy = (local[:, None, :] - part[:-1]).transpose(2, 0, 1)
        t = np.clip((dx*vx + dy*vy) / np.maximum(vx*vx + vy*vy, 1.e-20), 0., 1.)
        if np.any((dx-t*vx)**2 + (dy-t*vy)**2 <= radius**2):
            return True
    return False


def _astar(free, weights, start, goal):
    """Octile A* with costs >= 1, no diagonal motion past a blocked corner."""
    # A blocked one-cell border avoids negative index wrap at map edges.
    free = np.pad(free, 1)
    weights = np.pad(weights, 1)
    start, goal = [(r+1, c+1) for r, c in (start, goal)]
    diagonal = math.sqrt(2.)
    queue = [(0., 0., start)]
    cost, parent = {start: 0.}, {}
    while queue:
        _, g, current = heapq.heappop(queue)
        if g > cost[current]:
            continue
        if current == goal:
            path = [current]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return np.asarray(path[::-1]) - 1
        r, c = current
        for dr, dc in ((1, 0), (0, 1), (-1, 0), (0, -1),
                       (1, 1), (-1, 1), (1, -1), (-1, -1)):
            i, j = neighbour = (r+dr, c+dc)
            if not free[neighbour] or (dr and dc and not (free[r, j] and free[i, c])):
                continue
            step = diagonal if dr and dc else 1.
            new = g + step * weights[neighbour]
            if new + 1.e-9 >= cost.get(neighbour, math.inf):
                continue
            cost[neighbour], parent[neighbour] = new, current
            dy, dx = abs(i-goal[0]), abs(j-goal[1])
            h = max(dx, dy) + (diagonal-1.) * min(dx, dy)
            heapq.heappush(queue, (new+h, new, neighbour))
    return []


class DetourPlanner:
    def __init__(self, map_path, clearance=.27):
        path = Path(map_path)
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        with Image.open(path.parent / cfg["image"]) as image:
            gray = np.flipud(np.asarray(image.convert("L")))
        if cfg.get("negate", 0):
            gray = 255 - gray
        # Trinary PGM unknown cells can be 205 even with free_thresh=0.25.
        occupied = ((255-gray)/255. >= cfg.get("free_thresh", .196)) | (gray == 205)
        self.grid = ApproachMap(occupied, cfg["resolution"], cfg["origin"], clearance)
        self._geometry(clearance)

    @classmethod
    def live(cls, grid, clearance=.27):
        # Online mode cannot access saved maps. Keep the current SLAM snapshot.
        planner = cls.__new__(cls)
        planner.grid = grid
        planner._geometry(clearance)
        return planner

    def _geometry(self,clearance):
        self.res = self.grid.resolution
        self.origin = self.grid.origin[:2]
        self.clearance = float(clearance)
        if not (0 < self.res < math.inf and 0 < self.clearance < math.inf):
            raise ValueError("Expected positive finite map resolution and clearance")
        self.upper = self.origin + np.array(self.grid.occupied.shape[::-1])*self.res
        # One enclosing disk per occupied pixel covers its entire square.
        self.radius = self.clearance + self.res * math.sqrt(.5)

    def mask(self, points):
        """Uninflated map in bottom-up row order, detached from the static map."""
        result = self.grid.occupied.copy()
        xy = _xy(points)
        xy = xy[((xy >= self.origin) & (xy < self.upper)).all(axis=1)]
        cols, rows = np.floor((xy-self.origin)/self.res).astype(int).T
        inside = (rows < result.shape[0]) & (cols < result.shape[1])
        result[rows[inside], cols[inside]] = True
        return result

    def intersects(self, path, points, margin=.35):
        """Check dynamic returns only, in metres, independent of the map."""
        if not 0 <= margin < math.inf:
            raise ValueError("Expected a nonnegative finite margin")
        return _near(_xy(path), _xy(points), margin)

    def _clear(self, path, mask):
        if (len(path) < 2 or not np.isfinite(path).all() or
                np.any(path <= self.origin + self.clearance) or
                np.any(path >= self.upper - self.clearance)):
            return False
        lo = np.maximum(0, np.floor((path.min(axis=0)-self.origin-self.radius)/self.res).astype(int))
        hi = np.floor((path.max(axis=0)-self.origin+self.radius)/self.res).astype(int) + 1
        rows, cols = np.nonzero(mask[lo[1]:hi[1], lo[0]:hi[0]])
        centers = self.origin + (np.column_stack((cols, rows)) + lo + .5)*self.res
        return not _near(path, centers, self.radius)

    def valid(self, path, points):
        """Validate complete segments against both static and observed occupancy."""
        return self._clear(_xy(path), self.mask(points))

    def plan(self, robot_xy, goal_xy, points):
        """Return an endpoint-preserving polyline, or [] if no safe route exists."""
        endpoints = _xy([robot_xy[:2], goal_xy[:2]])
        if (not np.isfinite(endpoints).all() or np.any(endpoints < self.origin)
                or np.any(endpoints >= self.upper)):
            return []
        mask = self.mask(points)
        distance = cv2.distanceTransform(np.pad((~mask).astype(np.uint8), 1),
                                         cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * self.res
        free = distance > self.radius
        start, goal = map(self.grid.cell, endpoints)
        if start == goal:
            return endpoints.tolist() if self._clear(endpoints, mask) else []
        if not free[start] or not free[goal]:
            return []
        _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        if labels[start] != labels[goal]:
            return []
        # Prefer roughly a metre of space around the centreline when available.
        weights = 1. + 7. * np.maximum(0., 1. - distance.astype(float))**2
        cells = _astar(free, weights, start, goal)
        if not len(cells):
            return []
        centers = self.origin + (cells[:, ::-1] + .5) * self.res
        raw = np.vstack((endpoints[0], centers, endpoints[1]))
        # Smooth progressively less in narrow passages. Validate every chord
        # after smoothing, and always retain the exact requested endpoints.
        for width in (.50, .25, .12, 0.):
            path = raw.copy()
            if width:
                sigma = width / self.res
                # Odd reflection preserves the end tangents without a long first or last step.
                n = math.ceil(4*sigma)
                extended = np.pad(raw, ((n, n), (0, 0)), mode="reflect", reflect_type="odd")
                path = cv2.GaussianBlur(extended, (1, 0), sigma)[n:-n]
                path[[0, -1]] = endpoints
            if self._clear(path, mask):
                return path.tolist()
        return []
