"""Metric queries over the latest ROS OccupancyGrid in its current local map frame."""
import math
import numpy as np
import cv2
from perception.approach import ApproachMap

RADIUS = .10  # circumscribed JetBot disk (chassis .1376 x .1188 m)


class ObservedGrid(ApproachMap):
    def __init__(self, grid, meta):
        if grid.shape != (meta['height'], meta['width']):
            raise ValueError('Grid shape mismatch')
        super().__init__(grid != 0, meta['resolution'], meta['origin'], RADIUS)
        self.version = meta['map_id']
        self.unknown = grid < 0
        free = np.pad((grid == 0).astype(np.uint8), 1)
        self.dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1,1:-1] * self.resolution
        # Bound the distance to any part of the nearest blocked cell from
        # anywhere in the query cell, including transitions at cell corners.
        self.clearance = self.dist - math.sqrt(2)*self.resolution
        self.safe = self.clearance >= RADIUS + .006

    def values(self, field, points, outside=-1.):
        ij = np.floor((np.asarray(points)-self.origin[:2])/self.resolution).astype(int)
        c, r = ij[...,0], ij[...,1]
        h, w = field.shape
        return np.where((r>=0)&(r<h)&(c>=0)&(c<w), field[r.clip(0,h-1),c.clip(0,w-1)], outside)

    def path_gap(self, path):
        # Sample segment interiors too. A point in between is at most 5 mm
        # farther from a sample, already reserved in the acceptance margin.
        p = np.asarray(path,dtype=float)
        if not len(p) or not np.isfinite(p).all():
            return -1.
        d = np.diff(p,axis=0)
        counts = np.maximum(1,np.ceil(np.linalg.norm(d,axis=1)/.01).astype(int))
        idx = np.repeat(np.arange(len(d)),counts)
        t = (np.arange(len(idx)) - (np.cumsum(counts)-counts)[idx])/counts[idx]
        points = np.vstack([p[:-1][idx]+t[:,None]*d[idx],p[-1]])
        return float(self.values(self.clearance,points).min()) - RADIUS - .005

    def component(self, pose):
        r, c = self.cell(pose)
        if not self._inside(r,c) or not self.safe[r,c]:
            return np.zeros_like(self.safe)
        _, labels = cv2.connectedComponents(self.safe.astype(np.uint8),connectivity=4)
        return labels == labels[r,c]

    def short_goals(self, pose, limit=3.2):
        # Rank unobstructed bearings. No waypoint is selected before this map.
        angles = pose[2]+np.deg2rad(np.arange(-180,180,5))
        lengths = np.arange(.05,limit+.001,.05)
        rays = np.array(pose[:2])+np.stack([np.cos(angles),np.sin(angles)],1)[:,None]*lengths[None,:,None]
        gap = self.values(self.clearance,rays)
        valid = np.logical_and.accumulate(gap >= .16, axis=1) & (gap >= .24)
        score = np.where(valid,lengths[None,:]+.5*np.minimum(gap,.65)
                         +.8*np.cos(angles[:,None]-pose[2]),-100.)
        out = []
        for i in np.argsort(-score.max(axis=1)):
            j = score[i].argmax()
            xy = rays[i,j].tolist()
            if lengths[j] >= .40 and score[i,j] > -99 and all(math.dist(q,xy)>.30 for q in out):
                out.append(xy)
            if len(out) >= 8:
                break
        return out
