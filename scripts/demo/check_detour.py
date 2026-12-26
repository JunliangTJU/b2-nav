#!/usr/bin/env python3
"""Independently score the two-leg detour probe from recorded evidence."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/runs/navigation"
CONFIG = ROOT / "configs/scenes/demos/warehouse_detour.yaml"
EPS = 1.e-6


def _same(a, b):
    return len(a) >= 2 and len(b) >= 2 and math.dist(a[:2], b[:2]) <= EPS


def _inside(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _passage(rows, box, reverse=False):
    """Find a continuous traversal between both Y faces of the rectangle.

    Rows are (time or path index, x, y). A side exit or retreat cancels entry.
    """
    lo, hi = box[1], box[3]
    if reverse:
        lo, hi = -hi, -lo
    entry = None
    for a, b in zip(rows, rows[1:]):
        y0, y1 = (-a[2], -b[2]) if reverse else (a[2], b[2])

        def crossing(y):
            f = (y-y0)/(y1-y0)
            if box[0] <= a[1] + (b[1]-a[1])*f <= box[2]:
                return a[0] + (b[0]-a[0])*f

        if entry is None and y0 <= lo < y1:
            entry = crossing(lo)
        if entry is not None:
            if y0 < hi <= y1:
                exit_time = crossing(hi)
                if exit_time is not None:
                    return [entry, exit_time]
            if not _inside(b[1:3], box):
                entry = None
    return None


def _planned(plan, box, reverse=False):
    path = [[i, *point[:2]] for i, point in enumerate(plan.get("points", []))]
    return _passage(path, box, reverse) is not None


def _route_gap(plan, points):
    """Minimum sensor-point distance to a plan, including segment interiors."""
    best = math.inf
    path = plan.get("points", [])
    for a, b in zip(path, path[1:]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        norm = dx*dx + dy*dy
        for x, y in points:
            f = ((x-a[0])*dx + (y-a[1])*dy) / norm if norm else 0.
            f = max(0., min(f, 1.))
            best = min(best, math.hypot(x-a[0]-f*dx, y-a[1]-f*dy))
    return best if math.isfinite(best) else None


def _fresh(rows):
    return bool(rows) and all(-.03-EPS <= r["sim_time"]-r["scan_time"] <= .45+EPS for r in rows) and all(
        0 < b["sim_time"]-a["sim_time"] <= .45+EPS and b["camera_frame"] > a["camera_frame"]
        and b["scan_time"] > a["scan_time"] for a, b in zip(rows, rows[1:]))


def _continuous(rows):
    # Learn the physics/control period from the recording, detect missing ticks.
    gaps = [b[0]-a[0] for a, b in zip(rows, rows[1:])]
    return len(gaps) >= 2 and min(gaps) > 0 and max(gaps) <= 1.5*median(gaps) + EPS


def _clear(row):
    c = row.get("clearance", {})
    n = c.get("points", 0)
    return (n > 0 and c.get("clear") is True and c["scan_hits"] == c["depth_hits"] == c["hit_points"] == 0
            and .85*n <= c["clear_points"] <= min(n, c["scan_clear"] + c["depth_clear"])
            and abs(c["clear_fraction"]-c["clear_points"]/n) < EPS)


def _stopped(item):
    execution, stop = item["execution"], item["stop"]
    return (execution["state"] == "SUCCEEDED" and execution["nav2_status"] == 4
            and stop["passed"] is True and stop["motion_enabled"] is False
            and stop["last_cmd"] == [0., 0.] and stop["observation_s"] >= 1.-EPS
            and 0 <= stop["translation_m"] <= .01 and 0 <= stop["yaw_change_rad"] <= .05)


def score(report, config):
    """Use the original scoring regions exclusively here, never in planning."""
    main = config["validation"]["main_zone"]
    side = config["forklift_crossing"]["side_zone"]
    release = config["forklift_crossing"]["release_zone"]
    detour, truck = report.get("detour") or {}, report.get("forklift_crossing") or {}
    probe = detour.get("probe", {})
    destination, origin = probe.get("destination", []), probe.get("origin", [])
    plans = detour.get("plans", [])
    events = detour.get("events", [])
    observations = detour.get("observations", [])
    trajectory = detour.get("trajectory", [])
    stops = probe.get("stops", [])
    samples = truck.get("samples", [])
    checks = {"navigation_succeeded": report.get("ok") is True}
    metrics = dict(plans=len(plans), control_samples=len(trajectory), observations=len(observations),
                   physical_samples=len(samples), stops=len(stops), contact_reports=truck.get("contact_reports"),
                   transient_brakes=sum(e["event"] == "transient" for e in events))
    out, back = ([r for r in trajectory if r[4] == leg] for leg in (1, 2))
    physical = [[truck["start_time"]+s[0], *s[1:]] for s in samples]
    first = plans[0] if plans else {}
    blocked = next((e for e in events if e["event"] == "blocked" and e["leg"] == 1), {})
    old = blocked.get("old_plan_id")
    brake = next((e for e in reversed(events) if e["event"] == "brake" and e["leg"] == 1
                  and e["plan_id"] == old and e["sim_time"] < blocked.get("sim_time", 0)), {})
    reroute = next((e for e in events if e["event"] == "rerouted" and e["leg"] == 1), {})
    changed = next((p for p in plans if p["id"] == reroute.get("plan_id")), {})
    returning = next((p for p in plans if p["leg"] == 2), {})
    cleared = next((e for e in events if e["event"] == "cleared"), {})
    motion = {e["event"]: e for e in truck.get("events", [])}
    fixed, reverse, returned = (motion.get(name, {}) for name in ("blocked", "reversing", "returned"))
    metrics["event_times_s"] = {name: event.get("sim_time") for name, event in (
        ("planned", first), ("brake", brake), ("blocked", blocked), ("rerouted", reroute),
        ("truck_blocked", fixed), ("truck_reversing", reverse), ("truck_returned", returned),
        ("cleared", cleared), ("return_plan", returning))}

    checks["initial_main_plan"] = bool(first and first["leg"] == 1 and first["active_cells"] == 0
        and _planned(first, main) and _same(first["points"][-1], destination)
        and _same(first["goal"], destination))
    checks["stopped_before_replan"] = checks["sustained_obstruction"] = False
    hits = []
    if brake and blocked:
        t0, t1 = brake["sim_time"], blocked["sim_time"]
        # The control trace logs the previous command. Physical rows log the
        # newly applied command on that same tick.
        controls = [r for r in out if t0+EPS < r[0] <= t1+EPS]
        stationary = [r for r in physical if t0-EPS <= r[0] <= t1+EPS]
        hits = [o for o in observations if o["leg"] == 1 and t0-EPS <= o["sim_time"] <= t1+EPS
                and o["on_path"] >= 4]
        # The initial braking sample still carries kinetic energy. Measure its
        # coast separately. Require a physical stop by the next fresh detection.
        hold = [r for r in stationary if len(hits) > 1 and r[0] >= hits[1]["sim_time"]-EPS]
        coast = stationary[:len(stationary)-len(hold)+1]
        drift = max((math.dist(r[1:3], hold[0][1:3]) for r in hold), default=None)
        yaw = max((abs(math.remainder(r[3]-hold[0][3], math.tau)) for r in hold), default=None)
        duration = hold[-1][0]-hold[0][0] if hold else 0.
        metrics.update(blocked_duration_s=t1-t0, hold_s=duration, hold_samples=len(hold),
                       brake_coast_m=sum(math.dist(a[1:3], b[1:3]) for a, b in zip(coast, coast[1:])),
                       brake_total_motion_m=sum(math.dist(a[1:3], b[1:3]) for a, b in zip(stationary, stationary[1:])),
                       hold_displacement_m=drift, hold_start_s=hold[0][0] if hold else None,
                       hold_yaw_change_rad=yaw, blocked_samples=len(hits),
                       obstacle_cells=blocked.get("cells"))
        checks["stopped_before_replan"] = bool(_continuous(controls) and _continuous(stationary)
            and duration >= 1.-EPS and drift <= .01 and yaw <= .05
            and abs(stationary[0][0]-t0) < EPS and abs(stationary[-1][0]-t1) < EPS
            and all(abs(v) <= EPS for row in controls + stationary for v in row[-2:]))
        checks["sustained_obstruction"] = bool(len(hits) == blocked["samples"] >= 8 and _fresh(hits)
            and all(len(o.get("route_hits", [])) == o["on_path"] for o in hits)
            and hits[0]["camera_frame"] == brake["camera_frame"] and hits[-1]["camera_frame"] == blocked["frame"]
            and abs(hits[-1]["sim_time"] - t1) < EPS and abs(blocked["duration_s"]-(t1-t0)) < EPS
            and blocked["cells"] > 0 and hits[-1].get("depth", []) + hits[-1].get("scan", []))
    checks["same_goal_reroute"] = bool(first and brake and blocked and changed and old == first["id"]
        and first["sim_time"] < brake["sim_time"] < blocked["sim_time"] <= changed["sim_time"]
        and changed["sim_time"] == reroute["sim_time"] and changed["leg"] == 1
        and changed["active_cells"] == blocked["cells"] and changed["id"] != old
        and all(e["goal"] == first["goal"] for e in (brake, blocked, reroute, changed))
        and _same(changed["points"][-1], destination) and _planned(changed, side)
        and not _planned(changed, main))
    obstacles = detour.get("obstacles", [])
    before, after = (_route_gap(plan, obstacles) for plan in (first, changed))
    metrics.update(original_plan_obstacle_gap_m=before, new_plan_obstacle_gap_m=after)
    checks["reroute_avoids_observation"] = bool(blocked and len(obstacles) == blocked["cells"]
        and before is not None and before <= .33+EPS and after is not None and after >= .27-EPS)
    metrics["planning_sources"] = [p["source"] for p in plans]

    outbound = [r for r in physical if out and r[0] <= out[-1][0]+EPS]
    inbound = [r for r in physical if back and r[0] >= back[0][0]-EPS]
    side_pass = _passage(outbound, side)
    main_pass = _passage(inbound, main, reverse=True)
    metrics.update(side_passage_s=side_pass, return_main_passage_s=main_pass)
    checks["side_traversal"] = bool(side_pass and changed and changed["sim_time"] < side_pass[0]
        and _passage(out, side) and not _passage(outbound, main))
    checks["truck_held_until_release"] = False
    if fixed and side_pass and reverse and returned:
        wait = [r for r in physical if fixed["sim_time"]-EPS <= r[0] <= reverse["sim_time"]+EPS]
        checks["truck_held_until_release"] = bool(wait and fixed["sim_time"] <= side_pass[0]
            and side_pass[1] <= reverse["sim_time"] < returned["sim_time"]
            and _inside(reverse["robot"], release) and _inside(wait[-1][1:3], release)
            and all(_inside(r[4:6], main) and _same(r[4:6], fixed["truck"]) for r in wait)
            and not _inside(returned["truck"], main))

    checks["sensor_confirmed_clear"] = False
    if cleared and returned:
        n = cleared["observations"]
        confirmations = [o for o in observations if o["sim_time"] <= cleared["sim_time"]+EPS][-n:]
        metrics["clear_samples"] = len(confirmations)
        checks["sensor_confirmed_clear"] = bool(hits and len(confirmations) == n >= 3 and _fresh(confirmations)
            and confirmations[0]["sim_time"] >= returned["sim_time"]-EPS
            and confirmations[0]["scan_time"] >= returned["sim_time"]-EPS
            and abs(confirmations[-1]["sim_time"]-cleared["sim_time"]) < EPS
            and all(_clear(o) and o["clearance"]["points"] == hits[-1]["on_path"] for o in confirmations)
            and cleared.get("clear") is True)
    checks["return_main"] = bool(returning and cleared and main_pass and _planned(returning, main, True)
        and returning["active_cells"] == 0 and _same(returning["goal"], origin)
        and _same(returning["points"][-1], origin) and _passage(back, main, True)
        and cleared["sim_time"] <= returning["sim_time"] < main_pass[0])
    gaps = [r[6] for r in physical]
    metrics["min_clearance_m"] = min(gaps, default=None)
    checks["physical_clearance"] = bool(gaps and truck.get("passed") is True and truck["finished_crossing"]
        and truck["contact_reports"] == 0 and all(math.isfinite(g) and g > 0 for g in gaps)
        and abs(min(gaps)-truck["min_clearance_m"]) < EPS
        and _continuous(physical))
    metrics["stop_errors_m"] = [math.dist(s["actual"][:2], goal[:2]) for s, goal in
                                 zip(stops, (destination, origin))]
    metrics["stop_observation_s"] = [s["stop"]["observation_s"] for s in stops]
    before_return = [r for r in physical if back and r[0] < back[0][0]]
    checks["two_verified_stops"] = bool(len(stops) == 2 and out and back and before_return and inbound
        and all(map(_stopped, stops)) and _same(stops[0]["execution"]["goal"], destination)
        and _same(stops[1]["execution"]["goal"], origin)
        and math.dist(stops[0]["actual"][:2], before_return[-1][1:3]) <= .01
        and math.dist(stops[1]["actual"][:2], inbound[-1][1:3]) <= .01
        and math.dist(out[-1][1:3], destination[:2]) <= .20+EPS
        and math.dist(back[-1][1:3], origin[:2]) <= .20+EPS)
    failed = [name for name, passed in checks.items() if not passed]
    return dict(ok=not failed, checks=checks, failed=failed, metrics=metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    tag = parser.parse_args(argv).tag
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", tag):
        parser.error("Expected a run tag")
    try:
        report = json.loads((RUNS / (tag + ".json")).read_text(encoding="utf-8"))
        result = score(report, yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
        json.dumps(result, allow_nan=False)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, yaml.YAMLError) as exc:
        result = dict(ok=False, checks={"valid_input": False}, failed=["valid_input"], metrics={}, error=str(exc))
    result["tag"] = tag
    (RUNS / (tag + "_detour_check.json")).write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
