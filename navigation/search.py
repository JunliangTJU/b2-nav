"""Task-local search memory and map-derived observation goals.

Inputs are an unlabelled occupancy map and robot observations. No scene entities,
object coordinates, scripted waypoints or simulator state are accepted.
"""
import math
import numpy as np
import cv2
from perception.approach import ApproachMap


class SearchMemory:
    def __init__(self):
        self.data = {'mode': 'known_map_active_search', 'observations': [],
                     'navigation_legs': [], 'visited_positions': [],
                     'target_discovered': False, 'state': 'OBSERVE'}

    def observe(self, pose, frames, found, sim_time):
        item = {'pose': list(pose), 'rendering_frames': [f['rendering_frame'] for f in frames],
                'candidate_counts': [len(f['matches']) for f in frames],
                'target_found': bool(found), 'sim_time': float(sim_time),
                'target_candidates': [{'rendering_frame': f['rendering_frame'], 'position': d['position'],
                    'category': d['category']} for f in frames for d in f['matches']]}
        self.data['observations'].append(item)
        self.data['visited_positions'].append(list(pose[:2]))
        if found:
            self.data['target_discovered'] = True
            self.data['discovery_observation_index'] = len(self.data['observations']) - 1
        return item

    def record_leg(self, goal, snapshot, trajectory, events):
        self.data['navigation_legs'].append({'goal': list(goal), 'result': dict(snapshot),
                                            'trajectory': list(trajectory), 'events': list(events)})


class MapObservationPlanner:
    def __init__(self, map_path, robot_radius, region, forward_yaw, travel_radius=3.2,
                 sample_step=.8, view_range=6.0):
        self.grid = ApproachMap.load(map_path, robot_radius)
        g = self.grid
        radius = int(math.ceil(g.radius / g.resolution + .5))
        blocked = cv2.dilate(g.occupied.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2),
            borderType=cv2.BORDER_CONSTANT, borderValue=1)
        self.safe = blocked == 0
        _, self.labels = cv2.connectedComponents(self.safe.astype(np.uint8), connectivity=4)
        self.region = tuple(region)
        self.forward_yaw, self.travel_radius = forward_yaw, travel_radius
        self.sample_step, self.view_range = sample_step, view_range
        self.seen = set()

    def visible_cells(self, pose):
        # Approximate horizontal RGB view coverage using conservative 2-D occlusion.
        g = self.grid
        angles = pose[2] + np.linspace(-math.radians(52), math.radians(52), 43)
        distances = np.arange(.15, self.view_range, .15)
        xx = pose[0] + np.cos(angles)[:, None] * distances
        yy = pose[1] + np.sin(angles)[:, None] * distances
        cols = np.floor((xx-g.origin[0])/g.resolution).astype(int)
        rows = np.floor((yy-g.origin[1])/g.resolution).astype(int)
        inside = (rows>=0)&(cols>=0)&(rows<g.occupied.shape[0])&(cols<g.occupied.shape[1])
        blocked = np.ones(inside.shape, bool)
        blocked[inside] = g.occupied[rows[inside], cols[inside]]
        clear = np.cumsum(blocked, axis=1)==0
        xmin, xmax, ymin, ymax = self.region
        valid = clear & inside & (xx>=xmin)&(xx<=xmax)&(yy>=ymin)&(yy<=ymax)
        coarse = np.column_stack((np.floor(xx[valid]/.25), np.floor(yy[valid]/.25))).astype(int)
        return set(map(tuple, coarse))

    def mark_observed(self, pose):
        self.seen.update(self.visible_cells(pose))

    def next_goal(self, pose, visited):
        g = self.grid
        cell = g.cell(pose[:2])
        if not g._inside(*cell) or not self.safe[cell]:
            return None
        label = self.labels[cell]
        xmin, xmax, ymin, ymax = self.region
        forward = np.array([math.cos(self.forward_yaw), math.sin(self.forward_yaw)])
        candidates = []
        for x in np.arange(xmin+.4, xmax, self.sample_step):
            for y in np.arange(ymin+.4, ymax, self.sample_step):
                xy = np.array([x, y]); distance = float(np.linalg.norm(xy-np.asarray(pose[:2])))
                if not 1.2 <= distance <= self.travel_radius:
                    continue
                if any(np.linalg.norm(xy-np.asarray(p)[:2]) < 1.2 for p in visited):
                    continue
                rc = g.cell(xy)
                if not g._inside(*rc) or self.labels[rc] != label:
                    continue
                for delta in (-math.pi/4, 0.0, math.pi/4):
                    yaw = self.forward_yaw + delta
                    gain = len(self.visible_cells((x,y,yaw)) - self.seen)
                    progress = float((xy-np.asarray(pose[:2])) @ forward)
                    score = gain/100 - .12*distance + .60*progress - .10*abs(delta)
                    if gain > 0:
                        candidates.append((score, distance, [float(x),float(y),float(yaw)], gain))
        if not candidates:
            return None
        score, distance, goal, gain = max(candidates, key=lambda c:(c[0],-c[1]))
        return {'pose': goal, 'expected_new_view_cells': gain, 'score': score,
                'source': 'unlabelled_occupancy_map_and_visited_memory'}
