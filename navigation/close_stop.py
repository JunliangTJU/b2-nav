"""Close visual stops for Demo 1. The final verdict still comes from three VLM RGB-D frames."""
import math
import cv2
import numpy as np

from navigation.shuttle_drive import ShuttleDrive
from navigation.staging import StagingMixin
from navigation.bin_sweep import BinSweepMixin
from perception.rgbd import backproject, optical_to_map


def surface_range(kind, rgb, depth, k, mount, pose, target):
    """Estimate horizontal range for braking only, on live points near the acquired object."""
    hsv=cv2.cvtColor(rgb[::3,::3],cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    cart=kind in ('beside','revisit')
    color=((h>=95)&(h<=133)&(s>=65)&(v>30) if cart
           else (h>=132)&(h<=175)&(s>=37)&(v>22))
    z=depth[::3,::3]
    j,i=np.nonzero(color & np.isfinite(z) & (z>.10) & (z<1.4))
    if len(i)<30:
        return None
    pts=backproject(np.column_stack((3*i,3*j)),z[j,i],k,optical_to_map(pose,mount))
    offset=pts[:,:2]-np.asarray(target[:2])
    keep=(np.linalg.norm(offset,axis=1)<(.45 if cart else .40))
    keep &= (pts[:,2]>(.38 if cart else .045)) & (pts[:,2]<(1.07 if cart else .43))
    if keep.sum()<30:
        return None
    pts=pts[keep,:2]
    axial=z[j[keep],i[keep]]
    near=np.percentile(axial,12)
    front=pts[abs(axial-near)<(.25 if cart else .18)]
    if len(front)<20:
        return None
    return math.dist(np.median(front,axis=0),pose[:2])


class CloseStopDrive(ShuttleDrive):
    """Re-use the normal navigation stack. Never send a translation outside PPO."""
    # Allow enough time to clear a short crossing at the normal travel speed.
    clear_interval_s=4.0
    crossing_timeout_s=36.
    route_limits=True
    show_progress=True
    retry_pause_s=.8

    def explore(self):
        # An edge crop is insufficient to reject a new cart as isolated. Look
        # at its measured bearing from the chosen pose before changing sites.
        if (self.vision.kind=='beside' and self.sweep and self.phase=='observe'
                and getattr(self,'centered_sweep',None)!=self.sweep):
            for obs in self.vision.row.get('candidates',[]):
                if obs.get('reason')!='NO_FORKLIFT_EVIDENCE':
                    continue
                xy=obs['position'][:2]
                yaw=math.atan2(xy[1]-self.pose[1],xy[0]-self.pose[0])
                if abs(math.remainder(yaw-self.pose[2],math.tau))<math.radians(25):
                    continue
                self.centered_sweep=self.sweep
                self.event('center_edge',sweep=self.sweep,call_id=self.vision.call_id,xy=xy,yaw=yaw)
                self.vision.reset_selection()
                return self.look(yaw,'画面边缘见蓝车，原地对准车身核对相邻物体')
        return super().explore()

    def approach(self):
        if self.vision.kind=='revisit':
            return super().approach()
        # NavFn endpoint includes a braking allowance. Stop on new range samples
        # before reaching it. No route is permitted through a blocked cell.
        return self.grid.propose(self.target,self.pose,.35)

    def decide(self):
        self.policy.terminal_depth_limit=.43
        cmd=super().decide()
        if cmd is not None or self.path is None or self.inspect_yaw is not None:
            return cmd
        # Inspect the sides of a stationary, already identified target from
        # different bearings. Replan from the new scan before any translation.
        # The traffic interlock, laser guard and the learned vote still apply.
        if not (self.phase=='approach' and self.vision.kind in getattr(self,'retry_approach_kinds',('single',))
                or self.phase=='search' and self.vision.kind=='revisit'):
            return None
        if (self.now-self.progress_at<.95 or abs(self.vel[0])>.01 or abs(self.vel[1])>.08
                or self.brake_at is not None or math.dist(self.goal,self.pose[:2])>.55):
            return None
        if getattr(self,'inspect_goal',None)!=self.goal:
            self.inspect_goal=list(self.goal)
            self.inspect_count=0
        if (self.inspect_count>=2 and self.phase=='approach'
                and hasattr(self,'change_approach') and self.change_approach()):
            return self.policy.stop('planning')
        offsets=(.64,-.64,.32,-.32,.68,-.68,0.)
        if self.inspect_count>=len(offsets):
            return None
        dx,dy=np.subtract(self.goal,self.pose[:2])
        yaw=math.atan2(dy,dx)+offsets[self.inspect_count]
        self.inspect_count+=1
        self.inspect_yaw=yaw
        self.reason='目标近旁持续静止，换角度复扫后重规划'
        self.event('inspect',yaw=yaw,reason=self.reason)
        return self.policy.stop('inspect')

    def brake_range(self, d, frame):
        return .50 if self.vision.kind=='revisit' else .466

    def tolerance(self):
        revisit=self.phase=='search' and self.vision.kind=='revisit'
        if not revisit and self.phase!='approach':
            return super().tolerance()
        remaining=math.dist(self.goal,self.pose[:2])
        if remaining>.72:
            return .035
        target=self.vision.memory['position'] if revisit else self.target
        frame=self.rig.camera.get_current_frame(clone=False)
        d=surface_range(self.vision.kind,self.rig.get_rgb(),
            np.asarray(frame['distance_to_image_plane']).squeeze(),self.vision.intrinsics,
            self.vision.mount,self.pose,target)
        if d is not None:
            self.policy.terminal_depth_limit=.35
        if self.now-getattr(self,'last_approach_log',-1.)>.30:
            self.last_approach_log=self.now
            self.event('close_range',surface_m=d,error_m=remaining,
                       camera_frame=int(frame['rendering_frame']))
        limited=.12 if revisit else (.36 if self.vision.kind=='single' else getattr(self,'cart_brake_radius',.22))
        # At the saved parking pose, do not turn away from an already
        # reachable cart just to chase the last few cm of SLAM residual.
        # The final three fresh views must still pass the same distance gate.
        threshold=self.brake_range(d,int(frame['rendering_frame']))
        if remaining<=limited and d is not None and d<=threshold:
            self.event('close_stop',surface_m=d,error_m=remaining,
                       camera_frame=int(frame['rendering_frame']))
            return limited
        return .024 if revisit else .033


class AlternateApproach:
    def change_approach(self):
        """Try a different observed side of the locked object after two failed scans."""
        used=getattr(self,'tried_approaches',{}).get(self.step_index,[])
        if len(used)>=4 or not self.locked:
            return False
        xy=np.asarray(self.pose[:2])
        center=np.asarray(self.target[:2])
        ray=xy-center
        radius=np.linalg.norm(ray)
        if not .39<radius<1.05:
            return False
        radial=ray/radius
        tangent=np.array([-radial[1],radial[0]])
        choices=[]
        for angle in np.deg2rad([55.,-55.,45.,-45.,32.,-32.]):
            candidate=center+.405*(np.cos(angle)*radial+np.sin(angle)*tangent)
            if min(np.linalg.norm(candidate-q) for q in [self.goal,*used])<.16:
                continue
            gap=self.grid.path_gap([xy,candidate])
            if gap<.085:
                continue
            score=min(.22,gap)+.10*abs(angle)
            choices.append((score,candidate.tolist()))
        if not choices:
            return False
        old=self.goal
        self.tried_approaches={self.step_index:used+[old]}
        dest=max(choices,key=lambda pair:pair[0])[1]
        self.choose('approach',[dest],'沿空闲侧靠近已确认的目标')
        self.reason='正面反复停车，改从可通行侧接近同一目标'
        self.event('change_approach',previous_goal=old,target=self.target,reason=self.reason)
        return True


class OneWayDrive(BinSweepMixin, StagingMixin, AlternateApproach, CloseStopDrive):
    """Keep the close-stop route and memory when PPO yields near a target."""
    retry_approach_kinds = ('single','beside')
    cart_brake_radius = .32

    def approach(self):
        if self.vision.kind!='single':
            return super().approach()
        # A short oblique approach keeps some free space ahead of the policy's
        # central depth rays. Choose the clearer side of the observed surface.
        xy=np.asarray(self.pose[:2])
        target=np.asarray(self.target[:2])
        bearing=math.atan2(*(xy-target)[::-1])
        choices=[]
        for offset in (22.,-22.,30.,-30.,15.,-15.):
            a=bearing+math.radians(offset)
            end=target+.35*np.array([math.cos(a),math.sin(a)])
            gap=self.grid.path_gap([xy,end])
            if gap>=.085:
                choices.append((min(.2,gap)-.003*abs(abs(offset)-22.),end.tolist()))
        if not choices:
            return super().approach()
        return dict(position=max(choices,key=lambda pair:pair[0])[1])

    def decide(self):
        before=self.vision.call_id
        command=super().decide()
        if (self.phase!='verify' or self.vision.kind!='single' or self.vision.call_id==before
                or getattr(self,'bin_corrections',0)>=2):
            return command
        row=self.vision.row
        if (row.get('decision')!='ACCEPT' or not row.get('xy') or not row.get('checks')
                or not .50<row['checks'][-1]['surface_distance_m']<.75):
            return command
        # A turn can change the visible face. Retain the association and the
        # failed exposure. Three new consecutive valid images are still required.
        self.target=list(row['xy'])
        plan=self.approach()
        if plan and self.grid.path_gap([plan['position']])>.06:
            self.bin_corrections=getattr(self,'bin_corrections',0)+1
            self.choose('approach',[plan['position']],'复核测距超限，重新接近同一料箱')
            self.event('range_correction',target=self.target,call_id=before+1,
                       distance_m=row['checks'][-1]['surface_distance_m'])
        return command

    def change_approach(self):
        # The first parking pose will be reused exactly. Keep its original approach.
        return self.vision.kind=='single' and super().change_approach()

    def brake_range(self, d, frame):
        # A stationary robot needs no rolling brake allowance. Let it turn
        # toward the locked object and start the ordinary three-frame VLM check.
        # Never use these pre-stop samples as station verification.
        normal=super().brake_range(d,frame)
        if (self.vision.kind not in self.retry_approach_kinds or self.path_id is None
                or d is None or not .40<=d<=.49
                or abs(self.vel[0])>.008 or abs(self.vel[1])>.035):
            self.still_path=None
            return normal
        if (getattr(self,'still_path',None)!=self.path_id
                or self.now-self.last_sample_time>.1 or frame<self.last_range_frame):
            self.still_path=self.path_id
            self.still_since=self.now
            self.still_frames=0
            self.last_range_frame=-1
        if frame>self.last_range_frame:
            self.last_range_frame=frame
            self.last_sample_time=self.now
            self.still_frames+=1
        return .49 if self.still_frames>=3 and self.last_sample_time-self.still_since>=.25 else normal
