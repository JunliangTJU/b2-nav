"""Choose observation poses for re-identifying a remembered instance.

Only sensor memory and an unlabelled occupancy map are consulted. A search
pose cannot confirm identity or replace a fresh, observation-based approach.
"""
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import yaml

from perception.approach import ApproachMap


def _map(path, clearance):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    with Image.open(path.parent / cfg["image"]) as image:
        gray = np.flipud(np.asarray(image.convert("L")))
    if cfg.get("negate", 0):
        gray = 255 - gray
    probability = (255 - gray) / 255.
    # Some trinary maps have a free threshold above the PGM unknown value.
    blocked = (probability >= cfg.get("free_thresh", .196)) | (gray == 205)
    unknown = blocked & (probability <= cfg.get("occupied_thresh", .65))
    grid = ApproachMap(blocked, cfg["resolution"], cfg["origin"], clearance)
    # Subtract the pixel half diagonal for a lower bound to occupied edges.
    free = np.pad((~blocked).astype(np.uint8), 1)
    distance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    gaps = (distance - math.sqrt(.5)) * grid.resolution
    _, components = cv2.connectedComponents((gaps >= clearance).astype(np.uint8), connectivity=4)
    return grid, unknown, gaps, components


def _visible_tail(grid, unknown, xy, target):
    """Metres inside the target footprint, or None for an occluded ray.

    Inspect every interval between grid-line crossings. A remembered depth
    point may be inside the modelled object. Allow a short, uninterrupted
    occupied suffix touching the target, never a wall followed by free space.
    """
    origin = (np.asarray(xy) - grid.origin[:2]) / grid.resolution
    end = (np.asarray(target) - grid.origin[:2]) / grid.resolution
    delta = end - origin
    cuts = [0., 1.]
    for a, b, d in zip(origin, end, delta):
        if abs(d) > 1e-10:
            edges = np.arange(math.floor(min(a, b)) + 1, math.ceil(max(a, b)))
            cuts.extend((edges-a)/d)
    cuts = np.unique(cuts)
    samples = np.append((cuts[:-1] + cuts[1:]) * .5, 1.)
    cells = np.floor(origin + samples[:, None]*delta).astype(int)
    cells[-1] = np.floor(end).astype(int)
    cols, rows = cells.T
    if unknown[rows, cols].any():
        return None
    occupied = grid.occupied[rows, cols]
    first = int(np.argmax(occupied)) if occupied.any() else len(occupied)
    if not occupied[first:].all():
        return None
    # At exact corner crossings do not peer between two touching obstacles.
    diagonal = np.flatnonzero((np.diff(cells[:first], axis=0) != 0).all(axis=1))
    if (grid.occupied[rows[diagonal], cols[diagonal+1]] |
            grid.occupied[rows[diagonal+1], cols[diagonal]]).any():
        return None
    tail = 0. if first == len(occupied) else math.dist(xy, target) * (1. - float(cuts[first]))
    return tail if tail <= .8 else None


def _angle_diff(a, b):
    return abs(math.remainder(a - b, math.tau))


def _coords(values, count):
    coords = tuple(map(float, values[:count]))
    if len(coords) != count or not all(map(math.isfinite, coords)):
        raise ValueError("Expected finite planar coordinates")
    return coords


def revisit_viewpoints(map_path, robot_pose, target_xy, observed_poses, visited, *, clearance=.4):
    """Rank reachable, separated observation poses, with yaw in radians.

    The observation direction is the bearing to the remembered point, which
    can differ from the original camera yaw for off-centre detections. The
    caller still checks live obstacles and repeats recognition after moving.
    """
    if not 0 < clearance < math.inf:
        raise ValueError("Expected a positive finite clearance")
    robot = _coords(robot_pose, 3)
    target = _coords(target_xy, 2)
    observations = [_coords(p, 3) for p in observed_poses]
    tried = [_coords(p, 2) for p in visited]
    grid, unknown, gaps, components = _map(map_path, clearance)
    start, end = grid.cell(robot), grid.cell(target)
    if (not grid._inside(*start) or not grid._inside(*end)
            or not components[start] or unknown[end]):
        return []

    def bearing(pt):
        return math.atan2(target[1]-pt[1], target[0]-pt[0])

    references = [(i, bearing(obs)) for i, obs in enumerate(observations)
                  if math.dist(obs[:2], target) > .1]
    if not references:
        return []
    # Sample fresh viewpoints along and around the historical sight lines.
    # Never forward a stored arrival pose to the controller as a goal.
    cells = {start}
    for _, yaw in references:
        for step in range(-12, 12):
            angle = yaw + step * math.pi/12
            for radius in (1.5, 2.2, 3., 3.9):
                cells.add(grid.cell((target[0] - radius*math.cos(angle),
                                     target[1] - radius*math.sin(angle))))

    candidates = []
    for cell in sorted(cells):
        if not grid._inside(*cell) or components[cell] != components[start]:
            continue
        center = (grid.origin[0] + (cell[1]+.5)*grid.resolution,
                  grid.origin[1] + (cell[0]+.5)*grid.resolution)
        turn = cell == start
        xy = robot[:2] if turn else tuple(map(float, center))
        gap = float(gaps[cell]) - math.dist(center, xy)
        yaw = bearing(xy)
        distance = math.dist(xy, target)
        travel = math.dist(xy, robot[:2])
        if gap < clearance:
            continue
        if turn:
            if not .5 <= distance <= 3.5 or _angle_diff(yaw, robot[2]) < math.radians(15):
                continue
            # SearchMemory appends the current observation before planning.
            # One new heading is possible here, but a second attempt is not.
            prior = tried[:-1] if tried and math.dist(tried[-1], xy) < .05 else tried
        else:
            if travel < .65 or any(math.dist(xy, obs[:2]) < .35 for obs in observations):
                continue
            prior = tried
        if any(math.dist(xy, p) < .65 for p in prior):
            continue
        tail = _visible_tail(grid, unknown, xy, target)
        if tail is None:
            continue
        error, index = min((_angle_diff(yaw, angle), i) for i, angle in references)
        score = -(3.*error + .18*travel + .45*abs(distance - 2.2))
        candidates.append(dict(pose=[*xy, yaw], source="instance_memory", turn_in_place=turn,
                               score=score, reference_index=index, view_error_rad=error,
                               target_range_m=distance, map_clearance_m=gap,
                               map_line_of_sight=True, target_occupied_tail_m=tail))
    candidates.sort(key=lambda c: (c["turn_in_place"], c["score"]), reverse=True)
    choices = []
    for c in candidates:
        if all(math.dist(c["pose"][:2], other["pose"][:2]) >= .65 for other in choices):
            choices.append(c)
            if len(choices) == 12:
                break
    return choices
