"""Small CPU A* for training local targets; never used as a driving controller."""
import heapq
import math
import numpy as np
import torch


def plan_path(start, goal, boxes, active, arena_half=2.5, box_half=.3):
    resolution=.2
    axis=np.arange(-arena_half+.3,arena_half-.3+.001,resolution)
    xx,yy=np.meshgrid(axis,axis)
    blocked=np.zeros(xx.shape,dtype=bool)
    for center,enabled in zip(boxes,active):
        if enabled:
            blocked |= (abs(xx-center[0])<=box_half+.18)&(abs(yy-center[1])<=box_half+.18)
    def cell(point):
        distance=(xx-point[0])**2+(yy-point[1])**2
        return tuple(np.unravel_index(np.where(blocked,np.inf,distance).argmin(),blocked.shape))
    a,b=cell(start),cell(goal)
    if blocked[a] or blocked[b]:
        raise RuntimeError('Sampled endpoint is inside the inflated training path grid')
    frontier=[(0.,0.,a)];cost={a:0.};parent={}
    while frontier:
        _,distance,current=heapq.heappop(frontier)
        if distance>cost[current]+1e-8:
            continue
        if current==b:
            nodes=[b]
            while nodes[-1]!=a:
                nodes.append(parent[nodes[-1]])
            nodes.reverse()
            points=[np.asarray(start),*[np.array([axis[c],axis[r]]) for r,c in nodes],np.asarray(goal)]
            clean=[points[0]]
            for point in points[1:]:
                if np.linalg.norm(point-clean[-1])>1e-5:
                    clean.append(point)
            return np.asarray(clean,dtype=np.float32)
        row,col=current
        for dr,dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            nxt=(row+dr,col+dc)
            if not (0<=nxt[0]<len(axis) and 0<=nxt[1]<len(axis)) or blocked[nxt]:
                continue
            if dr and dc and (blocked[row+dr,col] or blocked[row,col+dc]):
                continue
            new=distance+math.hypot(dr,dc)
            if new<cost.get(nxt,float('inf')):
                cost[nxt]=new;parent[nxt]=current
                priority=new+math.hypot(nxt[0]-b[0],nxt[1]-b[1])
                heapq.heappush(frontier,(priority,new,nxt))
    raise RuntimeError('No connected training path for sampled endpoints')


def path_target(paths, xy, lookahead=1.2):
    """Batched projection and lookahead, plus remaining-path potential.

    Reward uses the potential, NOT distance to the moving local target, so
    target movement cannot create reward just by changing the reference point.
    """
    segments=paths[:,1:]-paths[:,:-1]
    lengths=torch.linalg.vector_norm(segments,dim=-1)
    t=((xy[:,None]-paths[:,:-1])*segments).sum(-1)/lengths.square().clamp_min(1e-8)
    t=t.clamp(0,1)
    projected=paths[:,:-1]+t[:,:,None]*segments
    lateral=torch.linalg.vector_norm(projected-xy[:,None],dim=-1)
    nearest=lateral.masked_fill(lengths<1e-6,float('inf')).argmin(-1)
    cumulative=torch.cat((lengths.new_zeros((len(xy),1)),lengths.cumsum(-1)),dim=-1)
    batch=torch.arange(len(xy),device=xy.device)
    arc=cumulative[batch,nearest]+t[batch,nearest]*lengths[batch,nearest]
    target_arc=torch.minimum(arc+lookahead,cumulative[:,-1])
    index=(cumulative[:,1:]<target_arc[:,None]).sum(-1).clamp_max(paths.shape[1]-2)
    fraction=(target_arc-cumulative[batch,index])/lengths[batch,index].clamp_min(1e-8)
    target=paths[batch,index]+fraction[:,None]*segments[batch,index]
    potential=cumulative[:,-1]-arc+lateral[batch,nearest]
    return target,potential
