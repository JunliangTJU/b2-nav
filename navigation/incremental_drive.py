"""Early-exit sweep: one request in flight, newest synchronized observation wins."""
import math

import numpy as np

from navigation.incremental_brain import board,prompt,parse
from navigation.panorama_drive import PanoramaDrive,_request,delta_yaw
from navigation.panorama_points import points


class IncrementalDrive(PanoramaDrive):
    stream_filename='incremental.jsonl'
    crosscheck=False

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.updates=[]
        self.inflight=None

    def explore(self):
        if self.vision.kind!='beside':
            return super().explore()
        if self.budget-self.vision.call_id<7 or self.sweep>=6:
            return self.end('本局观察预算不足，安全停车')
        self.vision.reset_selection()
        self.path=self.path_id=self.target=self.goal=None
        self.candidates=[]
        self.locked=False
        self.phase='incremental'
        self.sweep+=1
        self.visited.append(list(self.pose))
        self.batch=[]
        self.sweep_start=self.now
        self.previous=self.pose[2]
        self.angle=0.
        self.next_angle=math.radians(9.)
        self.last_sample=self.vision.last_frame
        self.errors=0
        self.turn_sign=1 if self.sweep%2==0 else -1
        # Turn away from an already examined distractor. No scene heading is used.
        if self.views.rejected:
            x,y=self.views.rejected[-1]
            bearing=math.atan2(y-self.pose[1],x-self.pose[0])
            self.turn_sign=-1 if delta_yaw(bearing,self.pose[2])>=0 else 1
        self.reason='未确认目标，边旋转边读图'
        self.log_pano('start',turn_sign=self.turn_sign,reason=self.reason)
        self.event('incremental_start',sweep=self.sweep)
        return self.policy.stop()

    def refresh(self,final):
        frame=int(self.rig.camera.get_current_frame(clone=False)['rendering_frame'])
        if frame<=self.last_sample:
            return
        rgb=self.rig.get_rgb().copy()
        if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or not np.ptp(rgb):
            return
        self.last_sample=frame
        # The longitudinal samples are anchored to the start of this sweep so
        # that a rotating camera does not make the forward aisle disappear.
        anchor=[*self.pose[:2],self.visited[-1][2]]
        excluded=self.views.rejected+self.blocked_points
        options=points(self.grid,anchor,self.visited,excluded,horizon=4.3)
        if not options:
            return self.end('当前已知空地没有可达的新站位')
        self.stream_seq+=1
        self.budget-=1
        self.batch.append(dict(id=len(self.batch)+1,pose=list(self.pose),rgb=rgb,frame=frame))
        recent=self.batch[-4:]
        raw=self.save_image(f'inc_raw_{frame}.png',rgb)
        image=self.save_image(f'inc_{self.stream_seq}_map_{self.grid.version}.png',
                              board(self.grid,self.pose,recent,options))
        progress=math.degrees(self.angle)
        ingress=self.visited[0][2] if getattr(self, "show_progress",False) and self.sweep==1 else None
        lateral=ingress is not None
        question=prompt(self.instruction,self.pose,recent,options,self.views.rejected,self.updates,progress,final,crosscheck=self.crosscheck,ingress=ingress,lateral=lateral)
        payload=dict(image_path=str((self.vision.folder/image['image']).resolve()),
                     prompt=question,max_new_tokens=256,panorama_stream=True)
        info=dict(seq=self.stream_seq,id=len(self.batch),frame=frame,yaw_deg=math.degrees(self.pose[2]),
                  progress_deg=progress,capture_s=self.now,raw_image=raw['image'],raw_sha256=raw['image_sha256'],
                  candidates=options,anchor=anchor,visited=self.visited,excluded=self.views.rejected,
                  rejected=excluded,prior=self.updates[-5:],final=final,crosscheck=self.crosscheck,ingress=ingress,lateral=lateral,request=payload,**image)
        self.log_pano('request',**info)
        self.candidates=[c['xy'] for c in options]
        self.inflight=self.worker.submit(_request,self.vision.client,payload,self.vision.timeout),info
        self.next_angle=self.angle+math.radians(34.)
        self.reason=f'实时读图 #{self.stream_seq}，旋转中等待新判断'

    def consume(self):
        job,info=self.inflight
        self.inflight=None
        result={}
        stamp={k:info[k] for k in ('seq','id','frame','capture_s')}
        try:
            result=job.result()
            answer=parse(result['response']['text'],info['candidates'])
        except (TypeError,KeyError,RuntimeError,OSError,ValueError,OverflowError) as exc:
            self.log_pano('error',**stamp,reason='请求或格式错误 '+type(exc).__name__,**result)
            self.errors+=1
            # Let the local gateway release its in-flight request after a timeout.
            if getattr(self,'retry_pause_s',0):
                self.retry_at=self.now+self.errors*self.retry_pause_s
            if self.errors>=3:
                return self.end('连续三次增量读图失败')
            return
        self.errors=0
        self.log_pano('reply',**stamp,**result,**answer)
        self.updates.append(dict(seq=info['seq'],view=info['id'],sweep=self.sweep,
            heading=round(info['yaw_deg'],1),summary=answer['summary'],action=answer['action']))
        if answer['action']=='scan':
            self.reason='继续观察，'+answer['reason']
            if info['final']:
                return self.end('完整环视后仍无可执行决策')
            return
        point=answer['point_id']
        dest=next((p['xy'] for p in info['candidates'] if p['id']==point),None)
        self.accepted=dict(seq=info['seq'],action=answer['action'],point_id=point,xy=dest,
                           yaw_deg=answer['yaw_deg'],reason=answer['reason'])
        if dest is not None and not self.valid(dest):
            self.log_pano('invalidated',seq=info['seq'],reason='新地图已撤销选点')
            self.blocked_points.append(dest)
            return
        self.phase='inc_stop'
        self.reason='收到有效目标线索，停转复看' if point==0 else f'选定 P{point}，停止环视'
        self.log_pano('commit',**self.accepted,progress_deg=math.degrees(self.angle))
        self.stop_time=self.now
        return self.policy.stop()

    def valid(self,xy):
        ij=self.grid.cell(xy)
        return (self.grid._inside(*ij) and self.grid.component(self.pose)[ij]
                and self.grid.clearance[ij]>=.30)

    def decide(self):
        if self.phase not in ('incremental','inc_wait','inc_stop'):
            return super().decide()
        self.angle+=self.turn_sign*delta_yaw(self.pose[2],self.previous)
        self.previous=self.pose[2]
        if self.now-self.sweep_start>55.:
            return self.end('增量观察超时，安全停车')
        if self.phase=='inc_stop':
            if self.now-self.stop_time<.12 or abs(self.vel[1])>.035 or abs(self.vel[0])>.008:
                return self.policy.stop()
            a=self.accepted
            self.log_pano('settled',progress_deg=math.degrees(self.angle),seq=a['seq'])
            yaw=math.radians(a['yaw_deg'])
            if a['action']=='target':
                return self.look(yaw,'原地转向复核，'+a['reason'])
            if not self.valid(a['xy']):
                self.log_pano('invalidated',seq=a['seq'],reason='停稳时通路已改变')
                self.blocked_points.append(a['xy'])
                return self.explore()
            return self.viewpoint(a['xy'],yaw,f"VLM大脑选 P{a['point_id']}，朝向 {a['yaw_deg']}°")
        if self.inflight and self.inflight[0].done():
            result=self.consume()
            if result is not None:
                return result
        remain=math.tau-self.angle
        if remain<=0.:
            self.phase='inc_wait'
            self.reason='已转满一周，停车等待判断'
        if not self.inflight and self.now>=getattr(self,'retry_at',0.) and (self.angle>=self.next_angle or remain<=0):
            if self.budget-self.vision.call_id<=6:
                return self.end('增量搜索预算已用尽')
            result=self.refresh(remain<=math.radians(32.))
            if result is not None:
                return result
        if self.phase=='inc_wait':
            return self.policy.stop()
        # Keep overlap with the last submitted view if the remote reply is
        # slower than one normal sampling interval. Do not queue stale views.
        turn_step = .285
        if self.inflight and self.angle >= self.next_angle:
            turn_step = getattr(self,'waiting_turn_step',turn_step)
        return self.policy.turn(self.now,self.pose,self.pose[2]+self.turn_sign*min(turn_step,max(.055,remain)),
                                None,self.vel)
