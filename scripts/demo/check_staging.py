"""Offline audit of Demo 1 staging stops against the entire forklift swept region."""
import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.demo.encounter_report import Trace, distance, rows, sustained
from sim.forklift_crossing import footprint_gap


RADIUS = .10
EPS = 1.e-6
HOLD_S = .15
GUARDS = {"obstacle","close_laser","laser","depth","footprint","localization"}


def _swept_box(trace):
    """For fixed heading and straight travel the union is one longer oriented box."""
    a,b = trace.f[0],trace.f[-1]
    yaw = a[2]
    c,s = math.cos(yaw),math.sin(yaw)
    along = [(f[0]-a[0])*c+(f[1]-a[1])*s for f in trace.f]
    length,width = trace.size
    phases = [k for k,_ in groupby(r["truck_phase"] for r in trace.world)]
    origin,destination = trace.spec["waypoints"]
    complete = (phases==["ready","crossing","parked"] and distance(a,origin)<EPS
                and distance(b,destination)<EPS and along[-1]>0
                and all(v>=u-EPS for u,v in zip(along,along[1:])))
    if any(abs(math.remainder(f[2]-yaw,math.tau))>EPS
           or abs((f[1]-a[1])*c-(f[0]-a[0])*s)>EPS for f in trace.f):
        raise ValueError("叉车轨迹不是固定朝向的直线，无法按单程扫掠区域核算")
    midpoint = (min(along)+max(along))/2
    center = [a[0]+midpoint*c,a[1]+midpoint*s,yaw]
    return complete,center,length+max(along)-min(along),width


def _audit(trace, events, controls):
    t,tick,dt = trace.t,trace.tick,trace.dt
    if (abs(dt-1/60)>EPS or any(e["sim_time"] not in trace.index for e in events)
            or any(not all(map(math.isfinite,(*p,*f,*r["measured"],*r["command"])))
                   for p,f,r in zip(trace.p,trace.f,tick))):
        raise ValueError("需要时间对齐的 60 Hz 物理、控制和事件记录")
    complete,center,length,width = _swept_box(trace)
    gaps = [footprint_gap(p,center,length,width,radius=RADIUS) for p in trace.p]
    step = [i for i,r in enumerate(tick) if r["step"]==2]
    if not step:
        raise ValueError("缺少第二站物理记录")
    end = step[-1]+1
    n = math.ceil(HOLD_S/dt-EPS)
    idx = trace.index
    def still(i):
        v,w = tick[i]["measured"]
        return abs(v)<=.01 and abs(w)<=.05 and trace.robot_ds[i]<=.01*dt

    def leaving(i):
        return abs(tick[i]["measured"][0])>.02 and trace.robot_ds[i]>.02*dt

    def window(lo,hi):
        # Half-open interval. Use every recorded pose through the last held tick.
        nearest = min(range(lo,hi),key=gaps.__getitem__)
        return dict(start_s=t[lo],end_s=t[hi] if hi<len(t) else t[-1]+dt,duration_s=(hi-lo)*dt,
                    min_gap_m=gaps[nearest],min_gap_at_s=t[nearest],
                    min_actual_truck_gap_m=min(trace.gap[lo:hi]))

    def observation(i,limit):
        settled = sustained(i,limit,n,still)
        depart = sustained(i,limit,math.ceil(.10/dt-EPS),leaving)
        # An arrival is emitted on the last moving tick. Never extend an
        # unproven stop through subsequent travel to another observation.
        if depart is not None and depart<=i:
            depart = sustained(i+1,limit,math.ceil(.10/dt-EPS),leaving)
        hi = depart if depart is not None else limit
        item = window(i,hi)
        item.update(departure_s=t[depart] if depart is not None else None,
                    stationary_s=None,stationary_hold=None)
        if settled is not None and settled+n<=hi:
            until = next((k for k in range(settled+n,hi) if not still(k)),hi)
            item.update(stationary_s=t[settled],stationary_hold=window(settled,until))
        return item

    arrivals = [e for e in events if e["step"]==2 and e["event"]=="arrival" and e["phase"]=="search"]
    views = [e for e in events if e["step"]==2 and e["phase"]=="observe"
             and e["event"] in ("stationary","vision")]
    staging = []
    for k,e in enumerate(arrivals):
        i = idx[e["sim_time"]]
        limit = idx[arrivals[k+1]["sim_time"]] if k+1<len(arrivals) else end
        item = observation(i,limit)
        observed = [v for v in views if t[i]<=v["sim_time"]<item["end_s"]]
        item.update(path_id=e["path_id"],arrival_s=t[i],arrival_gap_m=gaps[i],
                    vision_times_s=[v["sim_time"] for v in observed if v["event"]=="vision"])
        staging.append(item)
    # Additional stationary looks may have no separate navigation arrival.
    looks = [observation(idx[v["sim_time"]],end) for v in views if v["event"]=="stationary"]
    brakes = []
    guarded = set()
    for e in events:
        if e["event"]!="brake" or e["step"] not in (2,3):
            continue
        i = idx[e["sim_time"]]
        release = next((row for row in events if row["sim_time"]>t[i] and row["step"]==e["step"]
                        and row["event"] in ("brake","resume")),None)
        hi = idx[release["sim_time"]] if release else len(t)
        hi = next((j for j in range(i,hi) if tick[j]["step"]!=e["step"]),hi)
        valid = (e.get("hit_count",0)>0 and tick[i].get("interlock")=="brake"
                 and tick[i].get("scan_time")==e.get("scan_time") and e.get("scan_time") is not None
                 and 0<=t[i]-e["scan_time"]<=.35+EPS)
        if valid:
            guarded.update(j for j in range(i,hi) if tick[j].get("interlock")=="brake"
                           and not any(tick[j]["command"]))
        settled = sustained(i,hi,n,still)
        item = window(i,hi)
        item.update(step=e["step"],brake_s=t[i],sensor_trigger=valid,
                    resume_s=t[hi] if release and release["event"]=="resume" and hi==idx[release["sim_time"]] else None,
                    stationary_hold=window(settled,hi) if settled is not None else None,
                    zero_commands=all(not any(r["command"]) for r in tick[i:hi]))
        brakes.append(item)

    yields = {r["control_id"] for r in controls if r.get("yield_active") is True}
    # Turns can move the physical base origin slightly around the wheel axle.
    # A rotating chassis with negligible forward velocity still occupies its site.
    def stop_kind(i):
        r = tick[i]
        v,w = r["measured"]
        if abs(v)>.01 or (trace.robot_ds[i]>.01*dt and abs(w)<=.05):
            return None
        if i in guarded:
            return "traffic_brake"
        if r["phase"] in ("turn","observe","verify"):
            return "observation"
        if r.get("interlock") in GUARDS and not any(r["command"]):
            return "sensor_guard"
        if r.get("mode")=="ppo" and r.get("control_id") in yields:
            return "ppo_yield"
        return "other"

    crossings,stops = [],[]
    for inside,group in groupby(range(len(t)),key=lambda i:gaps[i]<=0):
        if not inside:
            continue
        indices = list(group)
        section = window(indices[0],indices[-1]+1)
        section.update(step=tick[indices[0]]["step"])
        crossings.append(section)
        # Do not split a single dwell just because the phase changes while
        # the robot is still motionless (turn -> observe -> planning).
        def category(i):
            kind = stop_kind(i)
            if kind in ("observation","other"):
                return "non_emergency"
            return kind
        for kind,seq in groupby(indices,key=category):
            group = list(seq)
            if kind is None or len(group)<n:
                continue
            item = window(group[0],group[-1]+1)
            item.update(step=tick[group[0]]["step"],kind=kind,
                        phases=[k for k,_ in groupby(tick[j]["phase"] for j in group)])
            stops.append(item)
    second = [b for b in brakes if b["step"]==2]
    checks = dict(complete_swept_region=complete,
        staging_evidence=bool(staging and looks) and all(
            s["stationary_hold"] and s["departure_s"] is not None and s["vision_times_s"] for s in staging),
        arrivals_clear=bool(staging) and all(s["arrival_gap_m"]>0 for s in staging),
        staging_until_departure_clear=bool(staging) and all(s["min_gap_m"]>0 for s in staging),
        observations_clear=bool(looks) and all(s["min_gap_m"]>0 for s in looks)
            and all(gaps[idx[v["sim_time"]]]>0 for v in views),
        brake_evidence=bool(second) and all(b["sensor_trigger"] and b["zero_commands"]
            and b["stationary_hold"] and b["resume_s"] is not None for b in second),
        second_step_crossing=any(w["step"]==2 for w in crossings),
        no_non_emergency_stop=not any(s["kind"]=="non_emergency" for s in stops))
    metrics = dict(robot_radius_m=RADIUS,dt_s=dt,min_stop_duration_s=HOLD_S,
        swept_box=dict(center=center,length_m=length,width_m=width),
        search_arrivals=staging,observations=looks,brakes=brakes,crossings=crossings,
        stops_in_swept_region=stops,
        min_staging_gap_m=min((s["min_gap_m"] for s in staging),default=None),
        min_brake_gap_m=min((s["min_gap_m"] for s in second),default=None),
        non_emergency_stop_s=sum(s["duration_s"] for s in stops if s["kind"]=="non_emergency"))
    return dict(tag=trace.result["tag"],ok=all(checks.values()),checks=checks,
                failed=[key for key,v in checks.items() if not v],metrics=metrics)


def check_staging(d: Path) -> dict:
    """Read one run folder, without writing files or feeding data into navigation."""
    trace = Trace(Path(d))
    return _audit(trace,rows(d,"events"),rows(d,"controls"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",metavar="TAG")
    parser.add_argument("--write",action="store_true",help="显式保存 staging_check.json，保留既有不同内容")
    args = parser.parse_args()
    if not args.tag or Path(args.tag).name!=args.tag or args.tag in (".",".."):
        parser.error("需要实跑标签")
    folder = ROOT/"outputs/runs/slam"/args.tag
    try:
        data = check_staging(folder)
        payload = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
        if args.write:
            output = folder/"staging_check.json"
            try:
                with output.open("x",encoding="utf-8") as stream:
                    stream.write(payload)
            except FileExistsError:
                if output.read_text(encoding="utf-8")!=payload:
                    raise ValueError("已有不同内容的审计报告，保留原文件") from None
        print(payload,end="")
        return 0 if data["ok"] else 1
    except (OSError,KeyError,TypeError,ValueError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
