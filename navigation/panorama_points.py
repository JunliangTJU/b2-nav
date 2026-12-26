"""Unranked observation positions on one live ObservedGrid snapshot.

The selector sees positions only. Camera direction and destination are left
to the caller. No files, persistent state or scene configuration are used.
"""
import math

import cv2
import numpy as np


# Center-to-obstacle bounds in metres, additional to the robot radius.
TRAVEL_MARGIN = .08
STOP_MARGIN = .28
SEPARATION = .90
REJECTED_DISTANCE = 1.10


def _locations(items):
    for item in items:
        if isinstance(item,dict):
            item = item.get('xy', item.get('position'))
        if item is not None:
            xy = np.asarray(item[:2],dtype=float)
            if xy.shape==(2,) and np.isfinite(xy).all():
                yield xy


def _reachable(grid, pose):
    """Connected component after reserving travel clearance, including at bends."""
    r,c = grid.cell(pose)
    if not grid._inside(r,c) or not grid.safe[r,c]:
        return None
    # A robot starting next to an obstacle may move out, never into a tighter
    # opening. The immutable footprint bound still applies at every cell.
    minimum = min(grid.radius+TRAVEL_MARGIN, grid.clearance[r,c])
    free = grid.safe & (grid.clearance>=minimum)
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    return labels==labels[r,c]


def points(grid, pose, visited=(), rejected=(), limit=12, *, horizon=None):
    """Return well-spaced map-frame cell centers, numbered for this query only.

    visited and rejected are current-session positions (xy or xy+yaw). Distances
    are Euclidean. Connectivity allows turns: NavFn must still validate a fresh
    route to whichever candidate the VLM selects. No candidate specifies a yaw.
    """
    if limit<=0 or pose is None or grid is None:
        return []
    robot = np.asarray(pose[:3], dtype=float)
    if robot.shape!=(3,) or not np.isfinite(robot).all():
        return []
    connected = _reachable(grid,robot)
    if connected is None:
        return []
    # Only the endpoint exclusions concern previously seen locations. They
    # must not cut off the way back through a visited junction.
    mask = connected & (grid.clearance>=grid.radius+STOP_MARGIN)
    r,c = np.nonzero(mask)
    xy = grid.origin[:2]+np.column_stack((c+.5,r+.5))*grid.resolution
    offset = xy-robot[:2]
    distance = np.hypot(offset[:,0],offset[:,1])
    keep = distance>=SEPARATION
    if horizon is not None:
        # Keep the requested scan local to the live robot. Sample only clear
        # approach corridors. A distance-transform bound covers the spaces
        # between ray samples (spacing <= 10 cm).
        keep &= distance <= horizon
        idx = np.flatnonzero(keep)
        steps=max(1,math.ceil(horizon/.1))
        for i in range(0,len(idx),512):
            ids=idx[i:i+512]
            rays=robot[:2]+offset[ids,None,:]*np.linspace(0.,1.,steps+1)[None,:,None]
            keep[ids] &= np.min(grid.values(grid.clearance,rays),axis=1) >= grid.radius+.12
    for positions,minimum in ((visited,SEPARATION),(rejected,REJECTED_DISTANCE)):
        for pos in _locations(positions):
            keep &= np.hypot(xy[:,0]-pos[0],xy[:,1]-pos[1])>=minimum
    if not keep.any():
        return []
    xy,offset,distance = xy[keep],offset[keep],distance[keep]
    clearance = grid.clearance[r[keep],c[keep]]

    # Reserve coverage down the currently observed forward opening, plus
    # an intermediate stop. Projection uses only the live robot heading.
    forward = np.array([math.cos(robot[2]),math.sin(robot[2])])
    along = offset@forward
    lateral = offset@np.array([-forward[1],forward[0]])
    selected = []
    nearest = distance.copy()

    def take(i):
        selected.append(i)
        np.minimum(nearest,np.hypot(xy[:,0]-xy[i,0],xy[:,1]-xy[i,1]),out=nearest)

    if along.max()>0:
        deep = np.flatnonzero(along>=along.max()-grid.resolution)
        far = deep[np.argmin(np.abs(lateral[deep]))]
        take(far)
        if limit>1 and distance[far]>=2*SEPARATION:
            mid = offset[far]/2
            available = np.flatnonzero(nearest>=SEPARATION)
            if len(available):
                delta = offset[available]-mid
                take(available[np.argmin(np.hypot(delta[:,0],delta[:,1]))])

    # Farthest-point sampling spreads labels on the remaining connected
    # space. Do not attach a semantic score, preferred destination or angle.
    while len(selected)<limit:
        k = int(nearest.argmax())
        if nearest[k]<SEPARATION:
            break
        take(k)
    selected.sort(key=lambda i: (math.atan2(lateral[i],along[i]),distance[i]))
    return [dict(id=n,xy=xy[i].tolist(),clearance_m=float(clearance[i]),
                 distance_m=float(distance[i])) for n,i in enumerate(selected,1)]
