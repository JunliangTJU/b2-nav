"""只读回放 Demo 1 交会。描述物理证据，独立于任务评分与导航。"""
import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sim.forklift_crossing import footprint_gap
from scripts.demo.check_detour import _clear


MOVES = (("crossing", "dwell_b"), ("returning", "dwell_a"), ("final_crossing", "parked"))
EVENTS = {"brake", "clear_candidate", "recross", "resume", "inspect", "rescan", "reopened"}
EPS = 1.e-6


def is_oneway(result):
    args = result["args"]
    return (bool(re.fullmatch(r"inc_oneway_[0-9]{8}_[0-9]{6}_[0-9]{6}",result["tag"]))
            and result["scene"]=="revisit" and args.get("incremental") is True
            and args.get("close_stop") is True and args.get("shuttle") is False
            and args.get("moving_pass") is False)


def rows(folder, name):
    with (folder / f"{name}.jsonl").open(encoding="utf-8") as src:
        return [json.loads(s) for s in src if s.strip()]


def distance(a, b):
    return math.dist(a[:2], b[:2])


def sustained(lo, hi, n, predicate):
    count = 0
    for i in range(lo, hi):
        count = count + 1 if predicate(i) else 0
        if count == n:
            return i + 1 - n
    return None


def hazard_updates(events, ticks):
    """First measured change after tentative clearance, if no explicit recross was logged.

    While braking, Traffic.monitor only writes a new hazard for a supported
    cluster of scan or depth hits. Do not infer a sensor hit from truck poses.
    """
    pending = None
    marks = {e['sim_time']: e for e in events if e['event'] in
             ('brake', 'clear_candidate', 'recross', 'resume')}
    updates = []
    for tick in ticks:
        t = tick['sim_time']
        if t in marks:
            e = marks[t]
            pending = e if e['event'] == 'clear_candidate' else None
        if not pending:
            continue
        if tick.get('interlock') != 'brake' or tick['step'] != pending['step']:
            pending = None
        elif (tick.get('hazard') and tick['hazard'] != pending['hazard']
              and tick['scan_time'] > pending['scan_time'] and not any(tick['command'])):
            updates.append(dict(event='hazard_update', source='ticks.jsonl', sim_time=t,
                                step=tick['step'], scan_time=tick['scan_time'],
                                camera_frame=tick['camera_frame'], hazard=tick['hazard'],
                                reason='检测到新的占道点，零速指令保持'))
            pending = None
    return updates


class Trace:
    def __init__(self, folder):
        self.result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        if (self.result["tag"] != folder.name or self.result["scene"] != "revisit"
                or (not self.result["args"].get("shuttle") and not is_oneway(self.result))):
            raise ValueError("需要 Demo 1 单程或往复叉车实跑标签")
        spec = yaml.safe_load((ROOT / "configs/scenes/demos/warehouse_revisit.yaml").read_text())["forklift_crossing"]
        self._load(self.result, spec, rows(folder, "evaluation"), rows(folder, "ticks"), rows(folder, "events"))

    @classmethod
    def from_records(cls, d):
        trace = cls.__new__(cls)
        trace._load(d.result, d.cfg["forklift_crossing"], d.evaluation, d.ticks, d.events)
        return trace

    def _load(self, result, spec, world, tick, events):
        self.result, self.spec = result, spec
        self.truck = result["forklift"]
        self.dt = result["dt"]
        self.size = spec["size"][:2]
        self.world, self.tick = world, tick
        self.events = [e for e in events if e["event"] in EVENTS]
        self.t = [s["sim_time"] for s in self.world]
        self.index = {t:i for i,t in enumerate(self.t)}
        if (not self.t or self.t != [r["sim_time"] for r in self.tick]
                or any(abs(t-(i+1)*self.dt)>EPS for i,t in enumerate(self.t))
                or any(e["sim_time"] not in self.index for e in self.events)):
            raise ValueError("物理、控制或事件时钟不匹配")
        self.p = [r["position"] for r in self.world]
        self.f = [r["truck"] for r in self.world]
        self.gap = [footprint_gap(p, f, *self.size) for p,f in zip(self.p,self.f)]
        self.robot_ds = [0.] + [distance(a,b) for a,b in zip(self.p,self.p[1:])]
        self.truck_ds = [0.] + [distance(a,b) for a,b in zip(self.f,self.f[1:])]
        self.first = {}
        for i,r in enumerate(self.world):
            self.first.setdefault(r["truck_phase"],i)

    def sample(self, i):
        if i is None:
            return None
        r = self.tick[i]
        return dict(sim_s=self.t[i], step=r["step"], phase=r["phase"], mode=r["mode"],
                    interlock=r.get("interlock"), path_id=r["path_id"], control_id=r.get("control_id"),
                    command=r["command"], measured=r["measured"], world_speed_mps=self.robot_ds[i]/self.dt,
                    truck_phase=self.world[i]["truck_phase"], truck_speed_mps=self.truck_ds[i]/self.dt,
                    gap_m=self.gap[i], robot=self.p[i], truck=self.f[i])

    def around(self, i):
        indices = {i-1,i,i+1} | {i+round(s/self.dt) for s in (-.5,-.15,.15,.5)}
        return [self.sample(j) for j in sorted(indices) if 0<=j<len(self.t)]

    def summary(self, lo, hi):
        return dict(start_s=self.t[lo], end_s=self.t[hi], duration_s=self.t[hi]-self.t[lo],
                    robot_path_m=sum(self.robot_ds[lo+1:hi+1]),
                    robot_displacement_m=distance(self.p[lo],self.p[hi]),
                    closest=self.sample(min(range(lo,hi+1), key=self.gap.__getitem__)))

    def leg(self, phase, finish):
        if phase not in self.first:
            return dict(phase=phase, reached=False)
        start = self.first[phase]
        # Clock-driven departures may begin between physics ticks.
        lo = start-1 if start and self.truck_ds[start]>EPS else start
        hi = self.first.get(finish,len(self.t)-1)
        data = self.summary(lo,hi)
        travel = self.truck_ds[lo+1:hi+1]
        speeds = [ds/self.dt for ds in travel if ds>EPS]
        interior = speeds[1:-1]
        held = [i for i in range(start,hi) if self.tick[i].get("interlock")=="brake"]
        data.update(phase=phase,reached=True,completed=finish in self.first,phase_start_s=self.t[start],
                    truck_path_m=sum(travel), measured_wait_s=sum(ds<=EPS for ds in travel)*self.dt,
                    interior_speed_range_mps=[min(interior),max(interior)] if interior else None,
                    robot_brake_s=len(held)*self.dt,
                    brake_at_start=self.tick[start].get("interlock")=="brake",
                    brake_at_end=self.tick[max(start,hi-1)].get("interlock")=="brake",
                    robot_start=self.sample(start), robot_end=self.sample(hi),
                    decisions=[dict(event=e["event"],sim_s=e["sim_time"]) for e in self.events
                               if self.t[start]<=e["sim_time"]<self.t[hi]])
        return data

    def passage(self, lo, release, stop):
        """Use the truck's actual earlier poses, never its intended route."""
        # Fixed yaw and a straight track allow an exact union of swept boxes.
        # Also verify the first overlap against an individual recorded pose.
        yaw = self.f[lo][2]
        c,s = math.cos(yaw),math.sin(yaw)
        def along(p):
            return p[0]*c+p[1]*s
        def across(p):
            return -(p[0]-self.f[lo][0])*s+(p[1]-self.f[lo][1])*c
        indices = range(lo,release)
        if any(abs(across(self.f[i]))>EPS or abs(self.f[i][2]-yaw)>EPS for i in indices):
            raise ValueError("叉车未沿同一直线移动")
        left,right = (fn(indices,key=lambda i:along(self.f[i])) for fn in (min,max))
        a,b = self.f[left],self.f[right]
        center = [(a[0]+b[0])/2,(a[1]+b[1])/2,yaw]
        length,width = self.size
        margin = width/2+.10
        y0 = across(self.p[release])
        side = 1 if y0>=0 else -1
        result = dict(entered=False,passed=False,truck_span_m=distance(a,b),
                      outside_at_release=abs(y0)>margin,search_until_s=self.t[stop-1])
        for i in range(release+1,stop):
            p = self.p[i]
            if footprint_gap(p,center,length+distance(a,b),width)>0:
                continue
            j = min(indices,key=lambda k:footprint_gap(p,self.f[k],length,width))
            overlap = footprint_gap(p,self.f[j],length,width)
            if overlap>0:
                continue
            result.update(entered=True,entry_s=self.t[i],truck_occupied_s=self.t[j],
                          past_gap_m=overlap,actual_gap_m=self.gap[i],robot=p,truck_then=self.f[j])
            # Require a full side-to-side crossing, not mere contact with an edge.
            axis = next((k for k in range(i,stop) if across(self.p[k])*side<=0),None)
            if axis is not None and footprint_gap(self.p[axis],center,length+distance(a,b),width)<=0:
                result["axis_crossing_s"] = self.t[axis]
                exit_ = next((k for k in range(axis,stop) if across(self.p[k])*side < -margin),None)
                if exit_ is not None:
                    result.update(exit_s=self.t[exit_],passed=abs(y0)>margin,
                                  min_actual_gap_m=min(self.gap[release:exit_+1]))
            break
        return result

    def episode(self, brake):
        lo = self.index[brake["sim_time"]]
        step = brake["step"]
        # Do not use a later brake's release or the next station's movement.
        limit = next((i for i in range(lo+1,len(self.t)) if self.tick[i]["step"]!=step),len(self.t))
        later = [e for e in self.events if lo<self.index[e["sim_time"]]<limit]
        stop = next((self.index[e["sim_time"]] for e in later if e["event"]=="brake"),limit)
        later = [e for e in later if self.index[e["sim_time"]]<stop]
        release = next((self.index[e["sim_time"]] for e in later if e["event"]=="resume"),None)
        hi = release if release is not None else stop
        still = sustained(lo,hi,math.ceil(.15/self.dt),lambda i:
            abs(self.tick[i]["measured"][0])<=.01 and abs(self.tick[i]["measured"][1])<=.05
            and self.robot_ds[i]<=.01*self.dt)
        data = self.summary(lo,hi-1)
        data.update(step=step,brake_s=self.t[lo],brake_samples=self.around(lo),
            zero_command_s=next((self.t[i] for i in range(lo,hi) if not any(self.tick[i]["command"])),None),
            zero_commands_throughout=all(not any(self.tick[i]["command"]) for i in range(lo,hi)),
            stationary=self.sample(still),resume_s=self.t[release] if release is not None else None,
            clear_candidate_s=[e["sim_time"] for e in later if e["event"]=="clear_candidate"],
            recross_s=[e["sim_time"] for e in later if e["event"]=="recross"],
            distinct_scans=len({t["scan_time"] for t in self.tick[lo:hi] if t.get("scan_time") is not None}))
        if still is not None:
            data.update(stopping_distance_m=sum(self.robot_ds[lo+1:still+1]),
                        hold_drift_m=max(distance(self.p[still],p) for p in self.p[still:hi]))
        if release is not None:
            moving = sustained(release,stop,math.ceil(.10/self.dt),lambda i:
                self.tick[i]["measured"][0]>.02 and self.robot_ds[i]>.02*self.dt)
            data.update(brake_hold_s=self.t[release]-self.t[lo],resume_samples=self.around(release),
                        resumed_motion=self.sample(moving),passage=self.passage(lo,release,stop))
        return data

    def moving_pass(self):
        """Find a complete step-2 yield and physical passage within a single moving leg."""
        trigger = self.first.get("crossing")
        episodes = [self._moving_episode(e) for e in self.events
                    if e["event"]=="brake" and e["step"]==2 and trigger is not None
                    and e["sim_time"]>=self.t[trigger]]
        if not episodes:
            return dict(passed=False, checks={"brake":False})
        # Never combine a prior stop with a later, unrelated release.
        return max(episodes, key=lambda e:(e["passed"],sum(e["checks"].values())))

    def _moving_episode(self, brake, *, oneway=False):
        episode = self.episode(brake)
        checks = dict.fromkeys(("mode","brake","stationary","zero_hold","fresh_release",
            "resumed_motion","occupied_strip","before_parking","continuous_truck","safe_gap"),False)
        args = self.result["args"]
        checks["mode"] = (all(args.get(k) is True for k in ("shuttle","close_stop","moving_pass"))
            and self.truck.get("moving_pass") is True and abs(self.dt-1/60.)<EPS)
        if oneway:
            # One-way encounters permit the truck to park before the robot enters.
            del checks["before_parking"], checks["continuous_truck"]
            checks["mode"] = is_oneway(self.result) and abs(self.dt-1/60.)<EPS
        lo = self.index[brake["sim_time"]]
        tick = self.tick[lo]
        checks["brake"] = (tick["step"]==2 and tick.get("interlock")=="brake"
            and lo>0 and self.tick[lo-1].get("interlock")!="brake"
            and brake.get("hit_count",0)>0 and tick.get("scan_time")==brake.get("scan_time")
            and tick.get("camera_frame")==brake.get("camera_frame") and tick.get("scan_time") is not None
            and 0<=self.t[lo]-tick["scan_time"]<=.35+EPS and any(
                self.tick[j]["step"]==2 and self.tick[j]["measured"][0]>.02
                and self.robot_ds[j]>.02*self.dt for j in range(max(0,lo-round(2/self.dt)),lo)))
        parked = self.first.get("parked")
        still = (episode.get("stationary") or {}).get("sim_s")
        moved = (episode.get("resumed_motion") or {}).get("sim_s")
        data = dict(passed=False,checks=checks,brake_s=self.t[lo],stationary_s=still,
                    resume_s=episode["resume_s"],resumed_motion_s=moved,
                    truck_parked_s=self.t[parked] if parked is not None else None)
        if episode["resume_s"] is None:
            return data
        release = self.index[episode["resume_s"]]
        resume = next(e for e in self.events if e["event"]=="resume" and e["sim_time"]==self.t[release])
        sample = self.tick[release]
        proof = resume.get("proof") or {}
        checks["fresh_release"] = (sample["step"]==resume["step"]==2
            and sample.get("scan_time") is not None and sample["scan_time"]==resume.get("scan_time")
            and sample["scan_time"]>self.t[lo] and 0<=self.t[release]-sample["scan_time"]<=.35+EPS
            and self.tick[release-1].get("scan_time") is not None
            and sample["scan_time"]>self.tick[release-1]["scan_time"]
            and sample["camera_frame"]==resume.get("camera_frame") and sample["camera_frame"]>tick["camera_frame"]
            and len(resume.get("probes",[]))==proof.get("points") and _clear({"clearance":proof}))
        checks["zero_hold"] = episode["zero_commands_throughout"] and episode["brake_hold_s"]>=.35-EPS
        if still is not None:
            j = self.index[still]
            checks["stationary"] = (episode["hold_drift_m"]<=.01 and
                all(abs(math.remainder(self.p[k][2]-self.p[j][2],math.tau))<=.05 for k in range(j,release)))
        passage = episode["passage"]
        for key in ("entry_s","axis_crossing_s","exit_s","truck_occupied_s"):
            if key in passage:
                data[key] = passage[key]
        if not passage["passed"]:
            return data
        entry,axis,exit_ = (self.index[passage[k]] for k in ("entry_s","axis_crossing_s","exit_s"))
        if not release<entry<axis<exit_:
            return data
        checks["resumed_motion"] = (moved is not None and self.t[release]<=moved<=self.t[entry]
            and any(t["command"][0]>.005 for t in self.tick[release:entry+1])
            and distance(self.p[release],self.p[exit_])>.25)
        if not oneway:
            checks["before_parking"] = parked is not None and release<entry<axis<exit_<parked

        # Reconstruct the occupied strip from truck samples taken during this brake only.
        # A side exit or a retreat before the opposite edge invalidates this passage.
        yaw = self.f[lo][2]
        c,s = math.cos(yaw),math.sin(yaw)
        def along(p):
            return p[0]*c+p[1]*s
        support = [along(p) for p in self.f[lo:release]]
        middle = (min(support)+max(support))*.5
        off = middle-along(self.f[lo])
        center = (self.f[lo][0]+off*c,self.f[lo][1]+off*s,yaw)
        length,width = self.size
        span = max(support)-min(support)
        checks["occupied_strip"] = (span>.10
            and all(footprint_gap(self.p[k],center,length+span,width)<=EPS
                    for k in range(entry,exit_))
            and any(footprint_gap(self.p[axis],p,length,width)<=0 for p in self.f[lo:release]))

        # Include both boundary steps. A phase label or a nonzero net displacement
        # cannot establish continuous motion, including during a direction change.
        steps = range(entry,exit_+1)
        delta = [(self.f[i][0]-self.f[i-1][0],self.f[i][1]-self.f[i-1][1]) for i in steps]
        signed = [(x*c+y*s)/self.dt for x,y in delta]
        speeds = [abs(v) for v in signed]
        if not oneway:
            profile = self.spec["moving_pass"]
            low,high = sorted((profile["approach_mps"],profile["cruise_mps"]))
            checks["continuous_truck"] = (low>0 and all(v*signed[0]>0 and low-EPS<=abs(v)<=high+EPS
                for v in signed) and all(abs(x*s-y*c)<EPS for x,y in delta)
                and all(abs(math.remainder(self.f[i][2]-yaw,math.tau))<EPS for i in steps))
        closest = min(steps,key=self.gap.__getitem__)
        checks["safe_gap"] = (self.gap[closest]>0 and self.result.get("contact_reports")==0
            and self.truck.get("contact_reports")==0
            and all(self.world[i].get("contact_reports")==0 for i in range(lo,exit_+1)))
        duration = self.t[exit_]-self.t[entry]
        robot_path = sum(self.robot_ds[entry+1:exit_+1])
        data.update(passed=all(checks.values()),duration_s=duration,checked_steps=len(steps),
            robot_path_m=robot_path,robot_displacement_m=distance(self.p[entry],self.p[exit_]),
            truck_path_m=sum(self.truck_ds[entry+1:exit_+1]),
            truck_displacement_m=distance(self.f[entry],self.f[exit_]),
            truck_min_speed_mps=min(speeds),truck_max_speed_mps=max(speeds),
            robot_mean_speed_mps=robot_path/duration,
            robot_entry_speed_mps=self.robot_ds[entry]/self.dt,
            robot_axis_speed_mps=self.robot_ds[axis]/self.dt,robot_exit_speed_mps=self.robot_ds[exit_]/self.dt,
            min_gap_m=self.gap[closest],min_gap_s=self.t[closest])
        return data

    def oneway(self):
        """Check A→B from actual physical samples, including the fractional last tick."""
        start,stop = self.first.get("crossing"),self.first.get("parked")
        phases = [p for p,_ in groupby(r["truck_phase"] for r in self.world)]
        truck = self.truck
        speed = self.spec["speed_mps"]
        a,b = self.spec["waypoints"]
        length = distance(a,b)
        ux,uy = (b[0]-a[0])/length,(b[1]-a[1])/length
        yaw = math.atan2(uy,ux)
        checks = dict(single_leg=phases==["ready","crossing","parked"]
                      and not truck.get("shuttle") and not truck.get("moving_pass"),
                      triggered=False,clock=False,constant_speed=False,no_wait=False,
                      no_reverse=False,parked_at_b=False,no_contact=False,yield_and_resume=False)
        data = dict(passed=False,checks=checks,truck_trigger_s=self.t[start] if start is not None else None,
                    truck_parked_s=self.t[stop] if stop is not None else None)
        if start is None or stop is None or not 0<start<stop:
            return data
        actual = [(e["event"],e["sim_time"],e["step"]) for e in truck["events"]
                  if e["event"] in ("crossing","parked")]
        checks["triggered"] = (actual==[("crossing",self.t[start],2),("parked",self.t[stop],2)]
            and truck["start_time"]==self.t[start] and all(t["step"]==2 for t in self.tick[start:stop])
            and all(distance(p,a)<=EPS for p in self.f[:start+1]))
        scheduled = self.t[start]+length/speed
        checks["clock"] = (self.spec["initial_delay_s"]==0 and abs(self.dt-1/60.)<EPS
            and truck.get("end_time") is not None and abs(truck["end_time"]-scheduled)<=EPS
            and -EPS<=self.t[stop]-scheduled<self.dt+EPS)
        # Project each measured displacement onto the configured axis. A wait
        # followed by a catch-up jump cannot pass the per-step speed test.
        steps = range(start+1,stop+1)
        delta = [(self.f[i][0]-self.f[i-1][0],self.f[i][1]-self.f[i-1][1]) for i in steps]
        travel = [x*ux+y*uy for x,y in delta]
        expected = [speed*max(0.,min(scheduled,self.t[i])-self.t[i-1]) for i in steps]
        checks["constant_speed"] = (all(abs(u-v)<EPS for u,v in zip(travel,expected))
            and all(abs(x*uy-y*ux)<EPS for x,y in delta) and abs(sum(travel)-length)<EPS
            and all(abs(math.remainder(f[2]-yaw,math.tau))<EPS for f in self.f))
        checks["no_reverse"] = all(s>=-EPS for s in travel)
        checks["no_wait"] = (all(self.truck_ds[i]>EPS for i in steps)
            and not any(e["event"].startswith("safety_") for e in truck["events"])
            and truck.get("safety_wait_s",0.)==0.)
        checks["parked_at_b"] = (stop<len(self.t)-1 and truck.get("finished_crossing") is True
            and all(distance(p,b)<=EPS for p in self.f[stop:]))
        checks["no_contact"] = (self.result.get("contact_reports")==truck.get("contact_reports")==0
            and all(s.get("contact_reports")==0 for s in self.world) and min(self.gap)>0.)
        speeds = [s/self.dt for s in travel[:-1]]
        closest = min(range(len(self.t)),key=self.gap.__getitem__)
        data.update(truck_distance_m=sum(self.truck_ds[start+1:stop+1]),
                    truck_duration_s=self.t[stop]-self.t[start],parked_hold_s=self.t[-1]-self.t[stop],
                    truck_min_speed_mps=min(speeds,default=None),truck_max_speed_mps=max(speeds,default=None),
                    min_gap_m=self.gap[closest],min_gap_s=self.t[closest])
        episodes = [self._moving_episode(e,oneway=True) for e in self.events
                    if e["event"]=="brake" and e["step"]==2 and self.t[start]<=e["sim_time"]<self.t[stop]]
        if episodes:
            chosen = max(episodes,key=lambda e:(e["passed"],sum(e["checks"].values())))
            checks.update(chosen["checks"],yield_and_resume=chosen["passed"])
            data.update({k:v for k,v in chosen.items() if k not in data})
            if "min_gap_m" in chosen:
                data["passage_min_gap_m"] = chosen["min_gap_m"]
        data["passed"] = all(checks.values())
        return data

    def report(self):
        single = is_oneway(self.result)
        legs = [self.leg("crossing","parked")] if single else [self.leg(*pair) for pair in MOVES]
        trigger = self.first.get("crossing")
        timeline = []
        for e in self.events:
            row = {k:e[k] for k in ("event","reason","scan_time","hit_count","depth_hits","proof",
                                    "camera_frame","map_id","hazard") if k in e}
            row["sample"] = self.sample(self.index[e["sim_time"]])
            timeline.append(row)
        report = dict(tag=self.result["tag"],scene=self.result["scene"],run_complete=self.result["ok"],
            close_stop=bool(self.result["args"].get("close_stop")),dt_s=self.dt,
            notes=["仅描述实测过程，不参与导航或任务评分。位置为世界坐标，hazard 为本局地图坐标。",
                   "command、measured 分别为本步下发和本步实测的线速度及角速度。world_speed_mps 来自连续物理位置。",
                   "停稳按线速及位移速度不超过 0.01 m/s、角速不超过 0.05 rad/s 持续 0.15 秒，恢复按前进速度及位移速度超过 0.02 m/s 持续 0.10 秒统计。",
                   "passed 要求同一站恢复后、下次制动前穿过本次让行期间叉车实际占用的区域，并从通道另一侧完全驶出。"],
            truck_trigger_s=self.t[trigger] if trigger is not None else None,
            truck_trigger_samples=self.around(trigger) if trigger is not None else [],
            closest=self.sample(min(range(len(self.t)),key=self.gap.__getitem__)),
            contact_reports=self.result.get("contact_reports"),truck_contact_reports=self.truck.get("contact_reports"),
            truck_speed_mps=self.spec["speed_mps"] if single else self.truck["speed_mps"],
            truck_reported_wait_s=self.truck.get("safety_wait_s"),
            truck_measured_wait_s=sum(r.get("measured_wait_s",0.) for r in legs),
            truck_events=[{k:e[k] for k in ("event","sim_time","phase","step","wait_s") if k in e}
                          for e in self.truck["events"]],
            legs=legs,timeline=timeline,hazard_updates=hazard_updates(self.events,self.tick),
            encounters=[self.episode(e) for e in self.events if e["event"]=="brake"])
        if single:
            report["oneway"] = self.oneway()
            report["notes"].append("单程模式的速度取自场景配置，逐步核对实际位移，末步按剩余距离截断。叉车停稳后允许机器人继续通过。")
        elif self.result["args"].get("moving_pass"):
            report["moving_pass"] = self.moving_pass()
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",metavar="TAG")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.tag):
        parser.error("请输入实跑标签")
    folder = ROOT/"outputs/runs/slam"/args.tag
    output = folder/"encounter.json"
    try:
        data = Trace(folder).report()
        text = json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2)+"\n"
        try:
            with output.open("x",encoding="utf-8") as dst:
                dst.write(text)
        except FileExistsError:
            if output.read_text(encoding="utf-8") != text:
                raise ValueError("交会报告与已有文件不同，保留原文件") from None
        print(output)
        if "oneway" in data and not data["oneway"]["passed"]:
            print("单程交会未通过", [k for k,v in data["oneway"]["checks"].items() if not v],file=sys.stderr)
            raise SystemExit(1)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
