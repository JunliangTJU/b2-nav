"""Offline U2/U3 physical audit. Never import this module in the navigator.

Clearance is sampled at each recorded physics step. It uses conservative oriented
boxes for the added warehouse props and the parked forklift including its forks.
The independent PhysX contact stream also covers the background warehouse USD.
"""
import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim.forklift_crossing import footprint_gap
from sim.warehouse_layout import expand_warehouse_props

RADIUS = .10
EPS = 1e-6


def _envelopes(config, omitted):
    floor = config['scene']['floor_z']
    # Include the mast up to the camera, but exclude overhead shelves and stock.
    top = floor + config['scene']['camera_mount']['translate'][2]
    boxes = {}
    for item in expand_warehouse_props(config):
        x, y, z = item['position']
        length, width, height = item['size_m']
        if item['id'] == omitted or z > top or z + height < floor:
            continue
        boxes[item['id']] = ((x, y, math.radians(item.get('yaw_deg', 0.))), length, width)
    truck = config['forklift_crossing']
    (x, y), (x2, y2) = truck['waypoints']
    boxes['forklift'] = ((x, y, math.atan2(y2-y, x2-x)), *truck['size'][:2])
    return boxes


def _rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def _stop(poses):
    x, y, yaw = poses[0]
    drift = max(math.hypot(a-x, b-y) for a, b, _ in poses)
    angle = max(abs(math.remainder(t-yaw, math.tau)) for _, _, t in poses)
    return drift, angle


def _outbound(folder, times, poses, checks, metrics):
    events = _rows(folder/'events.jsonl')
    arrivals = [e for e in events if e['event'] == 'arrival' and e['phase'] == 'outbound']
    # The local map is anchored at the initial robot pose. Register once only.
    x, y, yaw = poses[0]
    c, s = math.cos(yaw), math.sin(yaw)
    stops = []
    for event in arrivals:
        dx, dy = event['goal'][:2]
        goal = x+c*dx-s*dy, y+s*dx+c*dy
        t = event['sim_time']
        # Leave the first .20 s of the planned 1.25 s hold for physical braking.
        start = bisect_left(times, t+.20-EPS)
        end = bisect_left(times, t+1.20-EPS)
        if end >= len(times):
            break
        drift, angle = _stop(poses[start:end+1])
        stops.append(dict(sim_time=times[end], error_m=math.dist(goal, poses[end][:2]),
                          duration_s=times[end]-times[start], drift_m=drift, yaw_rad=angle))
    metrics['outbound_stops'] = stops
    metrics['outbound_errors_m'] = [r['error_m'] for r in stops]
    checks['physical_outbound'] = bool(stops and len(stops) == len(arrivals) and all(
        r['error_m'] <= .50 and r['duration_s'] >= 1.-EPS and r['drift_m'] <= .01
        and r['yaw_rad'] <= .05 for r in stops))
    metrics['return_error_m'] = math.dist(poses[-1][:2], poses[0][:2])
    checks['physical_return'] = metrics['return_error_m'] <= .50


def score(folder, result):
    folder = Path(folder)
    task = result['task']
    scene = {'u2': 'detour', 'u3': 'revisit'}[task]
    if result['scene'] != scene:
        raise ValueError('Wrong warehouse scene for physical audit')
    config = yaml.safe_load((ROOT/f'configs/scenes/demos/warehouse_{scene}.yaml').read_text())
    target = config['validation'].get('revisit_target_id')
    omit = result.get('args', {}).get('omit_target', False)
    boxes = _envelopes(config, target if omit else None)
    samples = _rows(folder/'evaluation.jsonl')
    times = [r['sim_time'] for r in samples]
    poses = [r['position'] for r in samples]
    if not samples or not all(len(p) == 3 and all(map(math.isfinite, (*p, t)))
                              for p, t in zip(poses, times)):
        raise ValueError('Missing or malformed physical trajectory')
    dt = result['dt']
    contacts = result.get('contact_reports')
    checks = dict(physical_timeline=dt > 0 and all(abs((i+1)*dt-t) < EPS for i,t in enumerate(times))
                  and abs(times[-1]-result.get('sim_seconds', -1.)) < EPS,
                  no_physical_contact=contacts == 0 and not result.get('contact_pairs'))
    metrics = dict(physical_samples=len(poses), contact_reports=contacts,
                   physical_path_m=sum(math.dist(a[:2], b[:2]) for a, b in zip(poses, poses[1:])),
                   max_displacement_m=max(math.dist(p[:2], poses[0][:2]) for p in poses),
                   robot_radius_m=RADIUS, clearance_model='oriented prop boxes + parked forklift incl. forks')
    # The original contact check is independent of this footprint calculation.
    closest = []
    for pose in poses:
        closest.append(min((footprint_gap(pose, *box, radius=RADIUS), name)
                           for name, box in boxes.items()))
    gap, index = min((g, i) for i, (g, _) in enumerate(closest))
    checks['positive_physical_clearance'] = gap > 0.
    metrics.update(min_clearance_m=gap, min_clearance_at_s=times[index],
                   nearest_obstacle=closest[index][1])
    clearance = ''.join(json.dumps(dict(sim_time=t, clearance_m=g), allow_nan=False)+'\n'
                        for t, (g, _) in zip(times, closest))
    output = folder/'clearance.jsonl'
    if output.exists():
        if output.read_text() != clearance:
            raise ValueError('Existing physical clearance trace differs from this recording')
    else:
        with output.open('x', encoding='utf8') as stream:
            stream.write(clearance)
    start = bisect_left(times, times[-1]-1.-EPS)
    drift, angle = _stop(poses[start:])
    metrics.update(final_stop_drift_m=drift, final_stop_yaw_rad=angle)
    checks['physical_final_stop'] = times[-1]-times[start] >= 1.-EPS and drift <= .01 and angle <= .05
    if task == 'u2':
        _outbound(folder, times, poses, checks, metrics)
    else:
        carts = [item['id'] for item in config['warehouse_props'] if item['category'] == 'dolly']
        gaps = {key: footprint_gap(poses[-1], *boxes[key], radius=RADIUS)
                for key in carts if key in boxes}
        other = min(g for k, g in gaps.items() if k != target)
        metrics.update(target_clearance_m=gaps.get(target), distractor_clearance_m=other,
                       target_omitted=omit)
        if not omit:
            # Independent geometry check. The three-frame RGB-D check still
            # has to validate the observed surface distance and instance.
            checks['physical_correct_cart'] = 0 < gaps[target] < other and gaps[target]+RADIUS <= 1.25
    return checks, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    directory = parser.parse_args().folder
    checks, metrics = score(directory, json.loads((directory/'result.json').read_text()))
    print(json.dumps(dict(checks=checks, metrics=metrics), indent=2, allow_nan=False))
    raise SystemExit(0 if all(checks.values()) else 1)
