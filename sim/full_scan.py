"""Collect one revolution via Isaac's native local RTX scan buffer.

The point-cloud callback alone may skip sectors under multi-camera rendering.
No coordinate transformation into world space and no synthetic ray fills.
"""
import numpy as np


class FullScan:
    def __init__(self, lidar):
        import omni.replicator.core as rep
        self.reader = rep.AnnotatorRegistry.get_annotator(
            'RtxSensorCpuIsaacCreateRTXLidarScanBuffer',
            init_params={'transformPoints':False})
        self.reader.attach([lidar.get_render_product_path()])
        self.last = None
        self.last_time = -1.
        self.period = 1./10.

    def __call__(self, now):
        if now-self.last_time < self.period-1e-7:
            return
        sample = self.reader.get_data()
        p = sample['data']
        if not len(p):
            return
        if np.array_equal(p, self.last):
            return
        x,y = p[:,0],p[:,1]
        a = np.arctan2(y,x)
        bins = np.unique(np.rint(a*360/np.pi).astype(int)%720)
        if len(bins)<650:
            return
        self.last = p.copy()
        self.last_time = now
        return dict(range=np.hypot(x,y),azimuth=a)

    def close(self):
        self.reader.detach()


def fresh_points(points, stamps, max_ns=135_000_000):
    """RTX's scan buffer can retain an unrefreshed tail across revolutions."""
    stamps=np.asarray(stamps).ravel()
    if len(points)!=len(stamps) or stamps.dtype.kind not in 'ui':
        raise RuntimeError('Invalid per-return RTX timestamps')
    keep = stamps.max()-stamps <= max_ns
    return points[keep]


def relative_times(points,stamp):
    # Isaac 4.5 on this rig exposes consecutive low 32-bit counters packed
    # together under a uint64 view. Detect by the interleaved firing interval.
    # Discard unused capacity and handle the modulo 4.295 s wrap.
    if stamp.dtype==np.uint64 and len(stamp)>100:
        words=stamp.view(np.uint32)[:len(points)]
        intervals=np.diff(words).view(np.int32)
        if np.mean((intervals>0)&(intervals<200000))>.6:
            return words
    if len(stamp)!=len(points):
        raise RuntimeError('RTX timestamp shape mismatch')
    return stamp


class TimedScan(FullScan):
    """One measured revolution only. Drop stale samples before angular min-binning."""
    def __init__(self,lidar):
        import omni.replicator.core as rep
        self.reader=rep.AnnotatorRegistry.get_annotator(
            'RtxSensorCpuIsaacCreateRTXLidarScanBuffer',
            init_params={'transformPoints':False,'outputTimestamp':True})
        self.reader.attach([lidar.get_render_product_path()])
        self.period=.1
        self.last_time=-1.
        self.newest=0
        self.stats=dict(frames=0,dropped=0,points=0,min_sectors=720)

    def __call__(self,now):
        if now-self.last_time<self.period-1.e-7:
            return
        data=self.reader.get_data()
        points=data['data']
        if not len(points):
            return
        info=data['info']
        if 'timestamp' not in info:
            raise RuntimeError(f'Missing native timestamps: {list(info)}')
        stamp=np.asarray(info['timestamp']).ravel()
        times=relative_times(points,stamp)
        if times.dtype==np.uint32:
            relative=(times-times[len(times)//2]).view(np.int32).astype(np.int64)
            first=int(np.median(relative))
            delta=relative-first
            # The active revolution is centered around the median timestamp.
            coherent=relative[abs(delta)<70_000_000]
            if not coherent.size:
                return
            new=int(coherent.max())
            newest=(int(times[len(times)//2])+new)%(1<<32)
            valid=(relative<=new)&(relative>=new-135_000_000)
            p=points[valid]
        else:
            p=fresh_points(points,times)
            newest=int(times.max())
        if self.newest==newest:
            return
        a=np.arctan2(p[:,1],p[:,0])
        sectors=len(np.unique(np.rint(a*360/np.pi).astype(int)%720))
        if sectors<620:
            return
        self.stats["counter_type"]=str(times.dtype)
        self.newest=newest
        self.last_time=now
        self.stats['frames']+=1
        self.stats['dropped']+=len(points)-len(p)
        self.stats['points']+=len(points)
        self.stats['min_sectors']=min(sectors,self.stats['min_sectors'])
        return dict(range=np.hypot(p[:,0],p[:,1]),azimuth=a)
