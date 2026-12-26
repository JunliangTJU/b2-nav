"""Read-only physical and temporal audit of the second-station bin search."""
from bisect import bisect_right
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .check_sweep_motion import _origin_motion
else:
    from check_sweep_motion import _origin_motion

DT,EPS = 1/60.,1.e-6
FOV_DEG = 108.8  # configs/sensors/camera.yaml, horizontal camera FoV
PHASES = {"bin_sweep","bin_wait","bin_stop"}
CHECKS = ("bin_timing","bin_stage_order","bin_no_early_switch","bin_trigger",
          "bin_in_place","bin_frame_alignment","bin_response_order","bin_async",
          "bin_progress","bin_relook","bin_full_coverage","bin_three_fresh_frames")


class Invalid(ValueError):
    def __init__(self,key,msg):
        super().__init__(msg)
        self.key = "bin_"+key


def require(condition,key,msg):
    if not condition:
        raise Invalid(key,msg)


def same_angle(deg,yaw,tol=EPS):
    return abs(math.remainder(deg-math.degrees(yaw),360.))<=tol


def rows(folder,name):
    with (folder/(name+".jsonl")).open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def missed(calls):
    # Transport failures by themselves are not evidence of a blocked view.
    valid = [v for v in calls if v["decision"]!="API_ERROR"]
    return (bool(valid) and not any(v.get("initial_ready") for v in calls)
            and calls[-1]["decision"]!="API_ERROR"
            and (not valid[-1].get("retry_zoom") or len(calls)>=6)
            and (valid[-1]["decision"] in ("NO_MATCH","AMBIGUOUS") or
                 (len(valid)>=2 and valid[-1]["decision"]=="ACCEPT")))


def stable(calls):
    last = calls[-3:]
    return (len(last)==3 and last[-1].get("initial_ready") is True
            and not any(r.get("initial_ready") for r in calls[:-1])
            and all(r["decision"]=="ACCEPT" and r.get("xy") is not None for r in last)
            and all(math.dist(v["xy"],last[-1]["xy"])<=.22+EPS for v in last[:-1]))


def max_gap(headings):
    ordered = sorted(angle%360. for angle in headings)
    return max(b-a for a,b in zip(ordered,ordered[1:]+[ordered[0]+360.]))


class Replay:
    def __init__(self,folder,metrics):
        self.metrics = metrics
        self.ticks,self.tf,self.world,maps = [rows(folder,name) for name in ("ticks","tf","evaluation","maps")]
        self.events = [e for e in rows(folder,"events") if e["step"]==2]
        self.paths = [r for r in rows(folder,"paths") if r["step"]==2]
        self.vision = [r for r in rows(folder,"vision") if r["step"]==2 and r["stage"]=="initial"]
        self.stages = rows(folder,"staging")
        self.stream = rows(folder,"bin_sweep") if (folder/"bin_sweep.jsonl").exists() else []
        self.index = {r["sim_time"]:i for i,r in enumerate(self.ticks)}
        mt = [r["sim_time"] for r in maps]
        require(len(self.index)==len(self.ticks)==len(self.tf)==len(self.world)>0
                and all(t["sim_time"]==tf["sim_time"]==w["sim_time"]
                        and abs(t["sim_time"]-(i+1)*DT)<EPS
                        for i,(t,tf,w) in enumerate(zip(self.ticks,self.tf,self.world)))
                and mt==sorted(mt) and all(m["map_id"]==i+1 and m["stamp_s"]<=m["sim_time"]+EPS
                                          for i,m in enumerate(maps)),"timing","物理、控制或地图时钟不连续")
        for records in (self.events,self.vision,self.stages,self.paths,self.stream):
            stamps=[r["sim_time"] for r in records]
            require(stamps==sorted(stamps) and all(t in self.index for t in stamps),
                    "timing","事件与物理时钟不一致")
        for r in self.stream:
            i=self.index[r["sim_time"]]
            tf=self.tf[i]
            require(self.ticks[i]["step"]==2 and r["map_id"]==tf["map_id"]==bisect_right(mt,r["sim_time"]+EPS)
                    and r["pose"]==tf["map_pose"] and r["pose"] is not None,
                    "timing","环视记录未绑定当步的地图与 SLAM 位姿")
        vision_events = [(e["sim_time"],e["call_id"],e["decision"]) for e in self.events
                         if e["event"]=="vision" and e["phase"]=="observe"]
        require(vision_events==[(v["sim_time"],v["call_id"],v["decision"]) for v in self.vision]
                and all(a["sim_time"]<b["sim_time"] and a["call_id"]+1==b["call_id"]
                        and a["rendering_frame"]<b["rendering_frame"] for a,b in zip(self.vision,self.vision[1:])),
                "frame_alignment","普通视觉调用事件、帧号或时序不一致")
        for v in self.vision:
            i=self.index[v["sim_time"]]
            tick=self.ticks[i]
            require(v["kind"]=="single" and v["rendering_frame"]==tick["camera_frame"]
                    and v["pose"]==self.tf[i]["map_pose"] and tick["step"]==2
                    and abs(tick["measured"][0])<=.008 and abs(tick["measured"][1])<=.035,
                    "frame_alignment","常规单箱视觉帧未与停车时刻对应")

    def run(self):
        choices=[e for e in self.events if e["event"]=="stage_choice"]
        arrivals=[e for e in self.events if e["event"]=="arrival" and e["phase"]=="search"]
        selected=[e for e in self.events if e["event"]=="selected"]
        replies=[e for e in self.stages if e["event"]=="reply"]
        self.metrics["staging_count"]=len(choices)
        require(len(choices)==len(arrivals)>0 and len(selected)==1
                and [(r["seq"],r["sim_time"]) for r in replies]==[(e["seq"],e["sim_time"]) for e in choices]
                and [e["sim_time"] for e in self.events if e["event"]=="choose" and e["phase"]=="search"]
                    ==[e["sim_time"] for e in choices],
                "stage_order","观察点选择、到达、锁定次数不符")
        groups=[list(group) for _,group in groupby(self.stream,key=lambda e:e["sweep"])]
        stage_rows={g[0]["stage_seq"]:g for g in groups}
        self.metrics["sweep_count"]=len(groups)
        self.metrics["request_count"]=sum(r["event"]=="request" for r in self.stream)
        require(len(stage_rows)==len(groups) and [g[0]["sweep"] for g in groups]==list(range(1,len(groups)+1))
                and set(stage_rows)<={e["seq"] for e in choices}
                and [r["seq"] for r in self.stream if r["event"]=="request"]
                    ==list(range(1,self.metrics["request_count"]+1)),
                "stage_order","环视与观察点编号不匹配")
        counted=0
        for j,(stage,arrival) in enumerate(zip(choices,arrivals)):
            last = j==len(choices)-1
            end = selected[0]["sim_time"] if last else choices[j+1]["sim_time"]
            at = arrival["sim_time"]
            require(stage["sim_time"]<at<end,"stage_order","未抵达观察点或过早切换观察点")
            views=[v for v in self.vision if at<v["sim_time"]<=end]
            counted+=len(views)
            records=stage_rows.get(stage["seq"],[])
            require(records or last,"no_early_switch","首视角未锁定，没有完成环视即换点")
            require(views and views[-1]["sim_time"]==end,"stage_order","选点或确认时缺少本次观察的新帧")
            a,b=self.index[at],self.index[end]
            first_end=records[0]["sim_time"] if records else end
            stationary=[e["sim_time"] for e in self.events if e["event"]=="stationary"
                        and e["phase"]=="observe" and at<e["sim_time"]<first_end]
            require(len(stationary)==1 and stationary[0]<views[0]["sim_time"]
                    and views[0]["rendering_frame"]>self.ticks[self.index[stationary[0]]]["camera_frame"] and
                    all(abs(math.remainder(v["pose"][2]-stage["yaw"],math.tau))<=math.radians(6.)
                        for v in views if v["sim_time"]<=first_end),
                    "trigger","初看未在指定朝向停稳后取帧")
            initial=self.world[self.index[views[0]["sim_time"]]:self.index[first_end]+1]
            require(initial and all(math.dist(r["position"][:2],initial[0]["position"][:2])<=.015
                    and abs(math.remainder(r["position"][2]-initial[0]["position"][2],math.tau))<.105
                    for r in initial),"in_place","初看时物理位置或朝向漂移")
            require(all(r["step"]==2 and r["command"][0]==0 and r["control_id"] is None
                        for r in self.ticks[a:b+1]) and not any(
                        at<=p["sim_time"]<=end or at<=p["requested_at"]<end for p in self.paths)
                    and not any(at<=e["sim_time"]<end and e["event"] in
                        ("choose","accept","viewpoint","stage_choice","frontiers","change_approach")
                        for e in self.events)
                    and not any(at<=r["sim_time"]<end for r in self.stages),
                    "in_place","观察期间存在平移指令、额外选点或路径")
            if not records:
                require(stable(views) and not any(e["event"]=="look" and at<e["sim_time"]<=end
                        for e in self.events) and not any(t["phase"] in PHASES for t in self.ticks[a:b+1]),
                        "three_fresh_frames","缺少首视角原地连续三帧锁定证据")
                self.metrics["first_view_lock"]=j==0
                continue
            self.sweep(records,stage,views,at,end,last)
        require(counted==len(self.vision),"stage_order","存在没有对应观察点的单箱视觉帧")

    def sweep(self,records,stage,views,at,end,last):
        first=records[0]
        start=first["sim_time"]
        initial=[v for v in views if v["sim_time"]<=start]
        require(first["event"]=="start" and at<start<end and first["turn_sign"] in (-1,1)
                and all(r["stage_seq"]==stage["seq"] for r in records)
                and missed(initial) and first["call_id"]==initial[-1]["call_id"]
                and initial[-1]["sim_time"]==start,"trigger","未匹配或多帧未稳定的触发证据不成立")
        expected="locked" if last else "exhausted"
        require(records[-1]["event"]==expected and records[-1]["sim_time"]==end,
                "no_early_switch","环视结束与锁定或换点不同步")
        a,b=self.index[start],self.index[end]
        sign=first["turn_sign"]
        poses=[r["position"] for r in self.world[a:b+1]]
        pivot=_origin_motion(poses)
        physical=sign*np.degrees(np.unwrap([p[2] for p in poses])-poses[0][2])
        valid=[i for i in range(a,b+1) if self.tf[i]["map_pose"] is not None]
        angles=[self.tf[i]["map_pose"][2] for i in valid]
        progress=dict(zip(valid,sign*np.degrees(np.unwrap(angles)-angles[0])))
        metric=dict(sweep=first["sweep"],stage_seq=stage["seq"],start_s=start,end_s=end,outcome=expected,
            physical_deg=float(physical[-1]),slam_deg=float(progress[b]),max_physical_deg=float(max(physical)),
            max_slam_deg=float(max(progress.values())),requests=0,replies_while_turning=0,
            pending_while_turning_s=0.,capture_frames=[],relooks=[],rejected=0,replies=0,
            initial_frames=[v["rendering_frame"] for v in initial],turn_sign=sign,**pivot)
        self.metrics["sweeps"].append(metric)
        require(pivot["pivot_max_drift_m"]<=.015 and pivot["base_max_displacement_m"]<=.10
                and pivot["rotation_center_offset_m"]<=.05,"in_place","物理转轴漂移超出原地转动范围")
        require(np.max(abs(np.diff(physical)))<3. and all(
            abs(progress[self.index[r["sim_time"]]]-r["progress_deg"])<EPS for r in records),
            "progress","环视进度与逐步 SLAM 累计转角不一致")
        require(all(r["phase"] in PHASES|{"turn","observe"} for r in self.ticks[a:b]),
                "in_place","环视与原地复看之间进入了额外导航阶段")
        last_frame=initial[-1]["rendering_frame"]
        headings=[0.]
        pending=target=committed=look=None
        looks,excluded=[],[]
        final=False
        for r in records[1:]:
            kind,t=r["event"],r["sim_time"]
            i=self.index[t]
            tick=self.ticks[i]
            if kind=="request":
                require(not any((pending,target,committed,look)) and r["id"]==metric["requests"]+1,
                        "response_order","存在并发请求、重复帧或未完成的原地复看")
                require(r["capture_s"]==t and r["frame"]==tick["camera_frame"]>last_frame
                        and same_angle(r["yaw_deg"],r["pose"][2]) and tick["phase"] in PHASES,
                        "frame_alignment","环视拍摄时刻、相机帧或朝向不一致")
                pending=r
                metric["requests"]+=1
                metric["capture_frames"].append(r["frame"])
                last_frame=r["frame"]
            elif kind in ("reply","error"):
                require(pending and all(r[k]==pending[k] for k in ("seq","id","frame","capture_s"))
                        and t>pending["sim_time"],"response_order","环视返回未与先前请求一一对应")
                j=self.index[pending["sim_time"]]
                turning=[k for k in range(j,i) if self.ticks[k]["command"][1]*sign>0
                         and physical[k+1-a]-physical[k-a]>.01]
                if kind=="reply":
                    require(r["action"] in ("scan","target") and 0<=r["first_content_s"]<=r["wall_s"]
                            and r["chunks"]>1 and r["response"]["backend"]=="api"
                            and r["transport"]=="sse","response_order","未记录有效流式推理")
                    metric["replies"]+=1
                    metric["pending_while_turning_s"]+=len(turning)*DT
                    metric["replies_while_turning"]+=int(bool(turning) and turning[-1]==i-1)
                    headings.append(float(physical[j-a]))
                    if r["action"]=="target":
                        target=r
                    else:
                        require(r["yaw_deg"] is None,"response_order","继续环视回复不应指定目标朝向")
                pending=None
            elif kind in ("commit","rejected"):
                require(target and r["seq"]==target["seq"] and t==target["sim_time"]
                        and r["yaw_deg"]==target["yaw_deg"] and math.isfinite(r["yaw_deg"]),
                        "response_order","处理的目标未对应当前返回")
                duplicate=any(abs(math.remainder(math.radians(r["yaw_deg"])-yaw,math.tau))<math.radians(14.)
                              for yaw in excluded)
                require(duplicate==(kind=="rejected"),"response_order","未按已复看排除的方向处理线索")
                if duplicate:
                    metric["rejected"]+=1
                else:
                    committed=r
                target=None
            elif kind in ("settled","final_look"):
                require(not any((pending,target,look)),"response_order","复看时存在未处理回复")
                if kind=="settled":
                    require(committed and r["seq"]==committed["seq"] and r["yaw_deg"]==committed["yaw_deg"]
                            and t-committed["sim_time"]>=.12-EPS and abs(tick["measured"][1])<=.035
                            and abs(tick["measured"][0])<=.008 and all(
                                not any(q["command"]) and q["phase"]=="bin_stop"
                                for q in self.ticks[self.index[committed["sim_time"]]:i]),
                            "relook","未停稳或复看朝向不符")
                    committed=None
                else:
                    require(not committed and physical[i-a]>=355.-EPS and progress[i]>=360.-EPS
                            and same_angle(r["yaw_deg"],r["pose"][2]),
                            "full_coverage","尚未转满即结束搜索")
                    final=True
                actions=[e for e in self.events if e["event"]=="look" and e["sim_time"]==t]
                require(len(actions)==1 and ("yaw_deg" not in r or same_angle(r["yaw_deg"],actions[0]["yaw"])),
                        "relook","缺少同步原地转向或朝向不符")
                look=actions[0]
                looks.append(t)
            elif kind in ("resume","locked","exhausted"):
                require(look and not any((pending,target,committed)),"relook","缺少新朝向的原地复看")
                stationary=[e["sim_time"] for e in self.events if e["event"]=="stationary"
                            and e["phase"]=="observe" and look["sim_time"]<e["sim_time"]<t]
                batch=[v for v in views if look["sim_time"]<v["sim_time"]<=t]
                require(len(stationary)==1 and batch and stationary[0]<batch[0]["sim_time"]
                        and batch[-1]["sim_time"]==t and batch[0]["rendering_frame"]>max(
                            last_frame,self.ticks[self.index[stationary[0]]]["camera_frame"])
                        and r["call_id"]==batch[-1]["call_id"]
                        and all(abs(math.remainder(v["pose"][2]-look["yaw"],math.tau))<=math.radians(6.)
                                for v in batch),"relook","复看朝向或停车后的新图像不符")
                metric["relooks"].append(dict(look_s=look["sim_time"],stationary_s=stationary[0],
                    frames=[v["rendering_frame"] for v in batch],outcome=kind))
                last_frame=batch[-1]["rendering_frame"]
                headings.extend(float(physical[self.index[v["sim_time"]]-a]) for v in batch
                                if v["decision"]!="API_ERROR")
                if kind=="locked":
                    require(stable(batch),"three_fresh_frames","锁定未使用复看后的连续三个新帧")
                else:
                    require(missed(batch) and (kind=="exhausted")==final,
                            "relook","复看未确认后没有继续环视或缺少最后原地复查")
                    if kind=="resume":
                        excluded.append(r["pose"][2])
                look=None
            else:
                raise Invalid("response_order","未知环视事件")
        require(looks==[e["sim_time"] for e in self.events if e["event"]=="look" and at<e["sim_time"]<=end]
                and len(views)==len(initial)+sum(len(e["frames"]) for e in metric["relooks"]),
                "relook","存在额外转向或跨复看复用证据")
        # While still searching, a reversal must not create a blind sector in
        # already traversed bearings. An early lock need not cover the rear.
        metric["max_view_gap_deg"]=(max_gap(headings) if final else
            max(float(x) for x in np.diff(sorted(headings))))
        require(metric["max_view_gap_deg"]<=FOV_DEG+EPS,
                "full_coverage","有效视角之间存在超过水平视场的缺口")
        if not last:
            require(metric["max_physical_deg"]>=355.-EPS and metric["max_slam_deg"]>=355.-EPS,
                    "full_coverage","主动换点前没有完整一圈的有效视野覆盖")
            stage_req=[q for q in self.stages if q["event"]=="request" and q["sim_time"]==end]
            require(stage_req and all(q["frame"]==last_frame for q in stage_req),
                    "frame_alignment","下一选点请求未使用原地复看的新帧")
        for key in ("replies_while_turning","pending_while_turning_s"):
            self.metrics[key]+=metric[key]
        require(metric["replies"]>0 and metric["pending_while_turning_s"]>0,
                "async","缺少与旋转真实重叠的流式推理")


def check_bin_sweep(folder: Path) -> dict:
    """No file writes. Successful first-view locks require no bin sweep log."""
    metrics = dict(sweep_count=0,sweeps=[],first_view_lock=False,request_count=0,
                   replies_while_turning=0,pending_while_turning_s=0.,staging_count=0)
    checks = {}
    try:
        Replay(Path(folder),metrics).run()
        checks=dict.fromkeys(CHECKS,True)
    except Invalid as exc:
        checks[exc.key]=False
        metrics["error"]=str(exc)
    except (OSError,ValueError,KeyError,TypeError,IndexError,StopIteration,OverflowError,np.linalg.LinAlgError) as exc:
        checks["bin_evidence"]=False
        metrics["error"]=type(exc).__name__
    return dict(ok=all(checks.values()),checks=checks,failed=[k for k,v in checks.items() if not v],metrics=metrics)
