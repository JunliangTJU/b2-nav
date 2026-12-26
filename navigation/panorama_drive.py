"""Live, pose-stamped visual stream and map-conditioned decisions for Demo 1."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
import time

import cv2
import numpy as np

from navigation.mission_drive import MissionDrive
from navigation.panorama_brain import board, prompt, parse
from navigation.panorama_points import points

N_VIEWS=8
SWEEP_PHASES=('panorama','pano_wait','pano_plan')
SUMMARY=('本局车载相机正在环视寻找“停在叉车旁边的那辆蓝色运输小车”。'
         '只分析此帧。统计有轮子的蓝色平板运输小车、看得清车身和门架或货叉的叉车。'
         '蓝色货架、料箱不是运输小车，托盘不是叉车。不可推测遮挡后有车。'
         '简述可见物体、遮挡、能换视角的开口及左右关系，不给路线。'
         '只返回JSON {"carts":0,"forklifts":0,"summary":"中文40字以内"}，数量按图填写。')


def describe(text):
    d=json.loads(text)
    if (not isinstance(d,dict) or any(type(d.get(k))!=int or not 0<=d[k]<=20
                                    for k in ('carts','forklifts')) or
        not isinstance(d.get('summary'),str) or not 1<=len(d['summary'].strip())<=160):
        raise ValueError('无效的环视摘要')
    return {k:d[k] for k in ('carts','forklifts','summary')}


def _request(client,payload,timeout):
    start=time.monotonic()
    response=client.infer(payload,timeout)
    return dict(response=response,wall_s=time.monotonic()-start,
                chunks=response.get('chunks',1),first_content_s=response.get('first_content_s'),
                transport=response.get('transport','json'))


def delta_yaw(current,previous):
    return math.remainder(current-previous,math.tau)


class PanoramaDrive(MissionDrive):
    def __init__(self,planner,policy,folder,stack,vision,rig,budget,max_views,*,instruction):
        super().__init__(planner,policy,folder,stack,vision,rig,budget,max_views)
        self.instruction=instruction
        self.sweep=0
        self.visited=[]
        self.blocked_points=[]
        self.panorama_log=stack.enter_context((folder/getattr(self,'stream_filename','panorama.jsonl')).open('x',buffering=1))
        # The authenticated relay serves one call at a time. Queue at most eight views
        # per sweep. All Isaac/ROS access and state changes stay on the physics thread.
        self.worker=stack.enter_context(ThreadPoolExecutor(max_workers=1,thread_name_prefix='pano'))
        self.stream_seq=0
        self.started=time.monotonic()

    def log_pano(self,event,**data):
        item=dict(event=event,sim_time=self.now,elapsed_s=time.monotonic()-self.started,
                  sweep=self.sweep,map_id=self.grid.version,pose=self.pose,**data)
        self.panorama_log.write(json.dumps(item,allow_nan=False,ensure_ascii=False)+'\n')
        print('[pano]',round(self.now,3),event,item.get('id',''),item.get('summary',item.get('reason','')),
              item.get('point_id',''),item.get('yaw_deg',''),flush=True)

    def save_image(self,name,rgb):
        p=self.vision.output/name
        ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError('环视图片无效')
        data=buf.tobytes()
        with p.open('xb') as out:
            out.write(data)
        return dict(image=os.path.relpath(p,self.vision.folder),image_sha256=sha256(data).hexdigest())

    def submit(self,stage,info,text,attempt=1):
        if self.budget<=self.vision.call_id:
            raise ValueError('本局推理预算已用尽')
        self.budget-=1
        self.stream_seq+=1
        payload=dict(image_path=str((self.vision.folder/info['image']).resolve()),
                     prompt=text,max_new_tokens=192 if stage=='sample' else 320,panorama_stream=True)
        self.log_pano(stage,seq=self.stream_seq,attempt=attempt,request=payload,**info)
        job=self.worker.submit(_request,self.vision.client,payload,self.vision.timeout)
        self.pending.append((job,stage,info,text,attempt,self.stream_seq))

    def explore(self):
        if self.vision.kind!='beside':
            return super().explore()
        # Never run the previous occlusion scorer as an implicit fallback.
        if self.budget-self.vision.call_id < N_VIEWS+1+6:
            return self.end('本局环视与复核预算不足，安全停车')
        if self.max_views and self.view_count>=self.max_views:
            return self.end('观察位置预算耗尽')
        self.vision.reset_selection()
        self.path=self.path_id=self.goal=self.target=None
        self.candidates=[]
        self.locked=False
        self.phase='panorama'
        self.sweep+=1
        self.visited.append(list(self.pose))
        self.batch=[]
        self.pending=[]
        self.sweep_start=self.now
        self.angle=0.
        self.previous=self.pose[2]
        self.last_sample=self.vision.last_frame
        self.reason='未找到满足相邻关系的目标，原地环视一周'
        self.log_pano('start',reason=self.reason,horizon=4.3)
        self.event('panorama_start',sweep=self.sweep)
        return self.policy.stop()

    def sample(self):
        i=len(self.batch)
        if i>=N_VIEWS or self.angle<i*math.tau/N_VIEWS:
            return
        frame=int(self.rig.camera.get_current_frame(clone=False)['rendering_frame'])
        if frame<=self.last_sample:
            return
        rgb=self.rig.get_rgb().copy()
        if rgb.dtype!=np.uint8 or rgb.shape!=(480,640,3) or not np.ptp(rgb):
            return
        self.last_sample=frame
        image=self.save_image(f'pan_{self.sweep}_rgb_{frame}.png',rgb)
        info=dict(id=i+1,frame=frame,yaw_deg=math.degrees(self.pose[2]),capture_s=self.now,
                  capture_pose=self.pose,capture_map_id=self.grid.version,progress_deg=math.degrees(self.angle),**image)
        self.batch.append(dict(id=i+1,frame=frame,rgb=rgb,pose=list(self.pose)))
        self.submit('sample',info,SUMMARY)

    def plan_from_map(self):
        self.phase='pano_plan'
        self.reason='VLM大脑结合环视图与实时地图选择下一观察位姿'
        self.options=points(self.grid,self.pose,self.visited,self.views.rejected+self.blocked_points,horizon=4.3)
        if any(v['forklifts'] for v in self.batch):
            self.options.append(dict(id=0,xy=list(self.pose[:2]),distance_m=0.,
                clearance_m=float(self.grid.values(self.grid.clearance,np.asarray(self.pose[:2])))))
        if not self.options:
            return self.end('当前地图没有连通且安全的新观察点')
        self.candidates=[v['xy'] for v in self.options]
        rgb=board(self.grid,self.pose,self.batch,self.options)
        question=prompt(self.instruction,self.pose,self.batch,self.options,excluded=self.views.rejected)
        image=self.save_image(f'pan_{self.sweep}_map_{self.grid.version}.png',rgb)
        info=dict(plan_s=self.now,plan_map_id=self.grid.version,plan_pose=list(self.pose),
                  candidates=self.options,visited=self.visited,excluded=self.views.rejected,rejected=self.views.rejected+self.blocked_points,**image)
        self.submit('plan',info,question)
        return self.policy.stop()

    def receive(self):
        while self.pending and self.pending[0][0].done():
            job,stage,info,text,attempt,seq=self.pending.pop(0)
            result={}
            try:
                result=job.result()
                raw=result['response']['text']
                if stage=='sample':
                    answer=describe(raw)
                else:
                    answer=parse(raw,self.options)
            except (ValueError,RuntimeError,OSError,KeyError,TypeError,OverflowError) as exc:
                self.log_pano('error',seq=seq,reason='请求或格式校验失败 '+type(exc).__name__,
                              stage=stage,attempt=attempt,**result,**info)
                if attempt<2 and self.budget>self.vision.call_id:
                    self.submit(stage,info,text,attempt+1)
                    continue
                return self.end('环视推理连续失败，安全停车')
            self.log_pano('reply' if stage=='sample' else 'choice',seq=seq,**info,**result,**answer)
            if stage=='sample':
                self.batch[info['id']-1].update(answer)
                continue
            # The network may be slow. Execute only the selected ID after checking
            # the current footprint and connectivity on a fresh SLAM grid.
            selected=next(c for c in self.options if c['id']==answer['point_id'])
            xy=selected['xy']
            yaw=math.radians(answer['yaw_deg'])
            why=f"VLM大脑选 P{selected['id']}，朝向 {answer['yaw_deg']:.0f}°，"+answer['reason']
            if selected['id']==0:
                return self.look(yaw,why)
            ij=self.grid.cell(xy)
            if (not self.grid._inside(*ij) or not self.grid.component(self.pose)[ij]
                    or self.grid.clearance[ij]<.30):
                self.log_pano('invalidated',reason='地图已改变，选点不可执行',xy=xy)
                self.blocked_points.append(xy)
                return self.explore()
            return self.viewpoint(xy,yaw,why)

    def decide(self):
        if self.phase not in SWEEP_PHASES:
            return super().decide()
        if self.now-self.sweep_start>90.:
            return self.end('环视超时，安全停车')
        outcome=self.receive()
        if outcome is not None:
            return outcome
        if self.phase=='panorama':
            self.angle+=delta_yaw(self.pose[2],self.previous)
            self.previous=self.pose[2]
            self.sample()
            remaining=math.tau-self.angle
            if remaining>0.:
                # Stay on the positive side of the wrap, slowing for the last arc.
                self.reason=f'原地环视 {math.degrees(self.angle):.0f}°，异步视觉分析 {len(self.batch)-len(self.pending)}/{N_VIEWS}'
                return self.policy.turn(self.now,self.pose,self.pose[2]+min(.285,max(.055,remaining)),None,self.vel)
            self.phase='pano_wait'
            self.reason='环视一周完成，停车汇总各方向返回结果'
            self.log_pano('circle',progress_deg=math.degrees(self.angle),samples=len(self.batch))
            if len(self.batch)!=N_VIEWS:
                return self.end('环视取帧不完整')
        if (self.phase=='pano_wait' and not self.pending
                and abs(self.vel[1])<.035 and abs(self.vel[0])<.008):
            return self.plan_from_map()
        return self.policy.stop()

    def no_path(self):
        if self.vision.kind=='beside' and self.phase=='search' and self.goal:
            self.blocked_points.append(self.goal)
            self.log_pano('invalidated',reason='路径不可达，重新观察',xy=self.goal)
            return self.explore()
        return super().no_path()
