"""Offline geometry checks for the three-stop warehouse demonstrations.

The map is read only. Reference stops and A* paths are for acceptance tests
and visualisation only, never inputs to the navigation controller.
"""
import heapq
from itertools import accumulate
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image


RADIUS = .25
EPS = 1e-9


def _xy(values):
    x, y = map(float, values[:2])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Non-finite world coordinate")
    return [x, y]


def _zone(values):
    x0, y0, x1, y1 = map(float, values)
    if not all(map(math.isfinite, (x0, y0, x1, y1))) or x0 >= x1 or y0 >= y1:
        raise ValueError(f"Invalid zone {values}")
    return [x0, y0, x1, y1]


def _inside(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _distances(path):
    return list(accumulate(map(math.dist, path, path[1:]), initial=0.))


def _passage(path, start, side, release):
    """Require the same northbound side-aisle exit as MissionForkliftMotion."""
    entry = None
    for i in range(start, len(path)):
        pt = path[i]
        if entry is None:
            if _inside(pt, side) and not _inside(pt, release):
                entry = i
        elif pt[1] < side[3] and not _inside(pt, side):
            entry = None
        elif pt[1] >= side[3] and pt[1] > path[entry][1] and _inside(pt, release):
            return entry, i
    return entry, None


def _distance(x, y, box):
    """Distance to a closed axis-aligned rectangle, zero on its interior."""
    dx = np.maximum(np.maximum(box[0] - x, x - box[2]), 0.)
    dy = np.maximum(np.maximum(box[1] - y, y - box[3]), 0.)
    return np.hypot(dx, dy)


def _hit(path, box):
    """First entry into the interior, in metres of arc length along the path."""
    travelled = 0.
    for a, b in zip(path, path[1:]):
        length = math.dist(a, b)
        lo, hi = 0., 1.
        for i in (0, 1):
            delta = b[i] - a[i]
            if abs(delta) < EPS:
                if not box[i] < a[i] < box[i+2]:
                    hi = -1.
                    break
            else:
                u, v = (box[i] - a[i]) / delta, (box[i+2] - a[i]) / delta
                lo, hi = max(lo, min(u, v)), min(hi, max(u, v))
        if (hi - lo) * length > EPS:
            return travelled + length * lo
        travelled += length
    return None


def _astar(blocked, start, goal):
    """Eight-neighbour shortest path. Diagonals require both adjacent cells."""
    h, w = blocked.shape
    for row, col in (start, goal):
        if not (0 <= row < h and 0 <= col < w) or blocked[row, col]:
            return []
    diagonal = math.sqrt(2)

    def heuristic(node):
        dy, dx = abs(node[0]-goal[0]), abs(node[1]-goal[1])
        return max(dy, dx) + (diagonal-1) * min(dy, dx)

    frontier = [(heuristic(start), 0., start)]
    cost, parent = {start: 0.}, {}
    while frontier:
        _, g, cur = heapq.heappop(frontier)
        if g > cost[cur]:
            continue
        if cur == goal:
            path = [cur]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        r, c = cur
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (-1, -1), (1, -1), (-1, 1)):
            i, j = nxt = (r + dr, c + dc)
            if not (0 <= i < h and 0 <= j < w) or blocked[i, j]:
                continue
            if dr and dc and (blocked[r, j] or blocked[i, c]):
                continue
            new = g + (diagonal if dr and dc else 1)
            if new + EPS < cost.get(nxt, math.inf):
                cost[nxt], parent[nxt] = new, cur
                heapq.heappush(frontier, (new + heuristic(nxt), new, nxt))
    return []


class _Grid:
    def __init__(self, map_yaml):
        path = Path(map_yaml)
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.r = float(meta["resolution"])
        self.ox, self.oy, yaw = map(float, meta["origin"])
        if yaw != 0. or not math.isfinite(self.r) or self.r <= 0:
            raise ValueError("Expected an axis-aligned map with positive resolution")
        with Image.open(path.parent / meta["image"]) as image:
            gray = np.flipud(np.asarray(image.convert("L")))
        # The warehouse PGM uses 205 for unknown even when free_thresh=.25.
        intensity = 255 - gray if meta.get("negate", 0) else gray
        self.raw = ((255 - intensity) / 255. >= meta.get("free_thresh", .196)) | (intensity == 205)
        h, w = self.raw.shape
        self.x = self.ox + (np.arange(w) + .5) * self.r
        self.y = self.oy + (np.arange(h) + .5) * self.r
        self.right, self.top = self.ox + w*self.r, self.oy + h*self.r
        # Exact centre-to-square distance for occupied pixels. Outside is solid.
        k = math.ceil(RADIUS / self.r + .5)
        d = np.maximum(np.abs(np.arange(-k, k+1)) - .5, 0.) * self.r
        kernel = (np.hypot(d[:, None], d) <= RADIUS + EPS).astype(np.uint8)
        self.static = cv2.dilate(self.raw.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                                 borderValue=1).astype(bool)

    def gap(self, box):
        """Physical clearance to cell edges, including the map boundary."""
        x0, y0, x1, y1 = box
        bounds = min(x0-self.ox, y0-self.oy, self.right-x1, self.top-y1)
        i, j = np.nonzero(self.raw)
        half = self.r / 2
        enlarged = [x0-half, y0-half, x1+half, y1+half]
        return max(0., min(bounds, float(_distance(self.x[j], self.y[i], enlarged).min(initial=np.inf))))

    def mask(self, box, radius=0.):
        return _distance(self.x, self.y[:, None], box) <= radius + EPS

    def cell(self, xy):
        return (math.floor((xy[1]-self.oy)/self.r + EPS),
                math.floor((xy[0]-self.ox)/self.r + EPS))

    def route(self, blocked, a, b):
        cells = _astar(blocked, self.cell(a), self.cell(b))
        if not cells:
            return []
        path = [a]
        for i, j in cells:
            point = [float(self.x[j]), float(self.y[i])]
            if math.dist(point, path[-1]) > EPS:
                path.append(point)
        if math.dist(b, path[-1]) > EPS:
            path.append(b)
        return path

    def connected(self, blocked, a, b):
        # Connectivity is identical to A* with corner cutting forbidden.
        _, labels = cv2.connectedComponents((~blocked).astype(np.uint8), connectivity=4)
        for i, j in map(self.cell, (a, b)):
            if not (0 <= i < len(self.y) and 0 <= j < len(self.x)) or not labels[i, j]:
                return False
        return bool(labels[self.cell(a)] == labels[self.cell(b)])

    def through(self, blocked, box):
        """Does the main rectangle connect its low and high y faces?"""
        rows = (self.y >= box[1]) & (self.y <= box[3])
        cols = (self.x >= box[0]) & (self.x <= box[2])
        free = ~blocked[np.ix_(rows, cols)]
        if not free.size:
            return False
        _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        return bool((set(labels[0]) & set(labels[-1])) - {0})


def verify_routes(config, map_yaml):
    """Return JSON-compatible checks, dimensions and world-coordinate paths."""
    grid = _Grid(map_yaml)
    crossing, validation = config["forklift_crossing"], config["validation"]
    mode = crossing["mode"]
    if mode not in ("revisit", "detour"):
        raise ValueError(f"Unsupported warehouse mission {mode}")
    start = _xy(config["scene"]["spawn"])
    first, second, last = stops = list(map(_xy, validation["stations"]))
    a, b = map(_xy, crossing["waypoints"])
    length, width, height = map(float, crossing["size"])
    if not all(0. < n < math.inf for n in (length, width, height)):
        raise ValueError("Expected three positive forklift dimensions")
    if abs(a[1] - b[1]) > EPS or abs(a[0] - b[0]) < EPS:
        raise ValueError("Expected two distinct horizontal forklift waypoints")
    trigger = _zone(crossing["trigger_zone"])
    minimum = float(crossing.get("min_travel_m", 0.))
    if not 0 <= minimum < math.inf:
        raise ValueError("Invalid minimum travel distance")

    def truck(x):
        return [x - length/2, a[1] - width/2, x + length/2, a[1] + width/2]

    box_a, box_b = truck(a[0]), truck(b[0])
    sweep = [min(box_a[0], box_b[0]), box_a[1], max(box_a[2], box_b[2]), box_a[3]]
    parked_a = grid.static | grid.mask(box_a, RADIUS)
    parked_b = grid.static | grid.mask(box_b, RADIUS)
    metrics = dict(resolution_m=grid.r, inflation_m=RADIUS, sweep_box_m=sweep,
                   sweep_static_gap_m=grid.gap(sweep),
                   station_sweep_gaps_m=[float(_distance(*pt, sweep)) for pt in stops],
                   endpoint_static_gaps_m=[grid.gap([*pt, *pt]) for pt in [start, *stops]])
    routes = {"first": grid.route(parked_a, start, first),
              "second": grid.route(parked_a, first, second),
              "return": grid.route(parked_b if mode == "revisit" else parked_a, second, last)}
    outbound = routes["second"]
    # Net displacement from plan start is independent of arc length and turns.
    index = next((i for i, pt in enumerate(outbound) if _inside(pt, trigger)
                  and math.dist(first, pt) >= minimum), None)
    point = outbound[index] if index is not None else None
    trigger_m = _distances(outbound)[index] if index is not None else None
    sweep_m = _hit(outbound, sweep)
    metrics.update(trigger_entry_m=trigger_m, trigger_xy_m=point, trigger_path_index=index,
                   trigger_displacement_m=math.dist(first, point) if point else None,
                   sweep_entry_m=sweep_m)
    checks = dict(sweep_clear=metrics["sweep_static_gap_m"] > EPS,
                  stops_clear_of_sweep=min(metrics["station_sweep_gaps_m"]) > RADIUS + EPS,
                  endpoints_clear=min(metrics["endpoint_static_gaps_m"]) > RADIUS + EPS,
                  second_intersects_sweep=sweep_m is not None,
                  trigger_before_crossing=trigger_m is not None and sweep_m is not None and trigger_m < sweep_m)
    if mode == "revisit":
        metrics["revisit_distance_m"] = math.dist(first, last)
        checks["revisit_near_first"] = metrics["revisit_distance_m"] < 1.8
        checks["second_with_truck_at_b"] = grid.connected(parked_b, first, second)
        carts = [item for item in config.get("warehouse_props", []) if item.get("category") == "dolly"]
        if carts or "revisit_target_id" in validation:
            ids = [min(carts, key=lambda c: math.dist(pt, c["position"][:2]))["id"]
                   for pt in (first, last)] if carts else [None, None]
            metrics["nearest_carts"] = ids
            checks["same_cart"] = bool(carts) and ids[0] == ids[1] == validation.get("revisit_target_id", ids[0])
    else:
        main = _zone(validation["main_zone"])
        side = _zone(crossing["side_zone"])
        release = _zone(crossing["release_zone"])
        # Follow the original path until the robot actually reaches the trigger.
        # Only then may it replan on the blocked map, including backtracking.
        routes["detour"] = []
        if index is not None:
            reroute = grid.route(parked_b, point, second)
            if reroute:
                routes["detour"] = outbound[:index] + reroute
            metrics["replan_xy_m"] = point
        side_mask = grid.mask(side)
        detour = routes["detour"]
        side_i, release_i = _passage(detour, index or 0, side, release)
        distances = _distances(detour)
        metrics.update(side_entry_m=distances[side_i] if side_i is not None else None,
                       side_xy_m=detour[side_i] if side_i is not None else None,
                       release_entry_m=distances[release_i] if release_i is not None else None,
                       release_xy_m=detour[release_i] if release_i is not None else None)
        checks.update(
            main_open=grid.through(parked_a, main),
            main_blocked=not grid.through(parked_b, main),
            second_uses_main=_hit(outbound, main) is not None and _hit(outbound, box_b) is not None,
            side_optional_when_open=grid.connected(parked_a | side_mask, first, second),
            side_required_when_blocked=not grid.connected(parked_b | side_mask, first, second),
            detour_uses_side=side_i is not None,
            release_after_side=release_i is not None,
            return_uses_main=_hit(routes["return"], main) is not None and _hit(routes["return"], box_b) is not None,
        )
    metrics["lengths_m"] = {}
    for name, path in routes.items():
        checks[name + "_reachable"] = bool(path)
        metrics["lengths_m"][name] = sum(map(math.dist, path, path[1:])) if path else None
    failed = [name for name, passed in checks.items() if not passed]
    return dict(ok=not failed, mode=mode, checks=checks, failed=failed, metrics=metrics, routes=routes)
