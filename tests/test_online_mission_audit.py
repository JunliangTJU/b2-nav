"""Independent negative controls for U4/U5. No calls to Kit or a model gateway."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import yaml

from scripts.demo.check_online_mission import check
from scripts.demo.score_online_mission import ROOT, dynamics, physical


def fixture(scene):
    cfg = yaml.safe_load((ROOT/f'configs/scenes/demos/warehouse_{scene}.yaml').read_text())
    revisit = scene=='revisit'
    origin, dest = cfg['forklift_crossing']['waypoints']
    truck_events = [dict(event='crossing', sim_time=1., step=2, robot=[4.4,3.5,0.])]
    truck = dict(events=truck_events,contact_reports=0,finished_crossing=True)
    result = dict(dt=.1,sim_seconds=20.,task='u5',scene=scene,contact_reports=0,args={},forklift=truck)
    d = NS(result=result,cfg=cfg,evaluation=[],ticks=[],paths=[],vision=[],events=[])
    for i in range(1,201):
        t = i/10
        if revisit:
            phase = 'ready' if t<1. else 'crossing' if t<9. else 'parked'
            f = min(1.,max(0.,(t-1)/8))
            x = 4.4
            y = min(5.6,4.6+.5*t) + min(3.,max(0.,t-8))
            v = .3 if t<2. or t>=8. else 0.
        else:
            phase = ('ready' if t<1 else 'crossing' if t<3 else 'blocked' if t<10
                     else 'reversing' if t<12 else 'returned')
            f = min(1.,max(0.,(t-1)/2),max(0.,(12-t)/2))
            x = 4.4-3.*min(1.,max(0.,(t-4)/2),max(0.,(12-t)/2))
            y = min(4.,3.+.5*t)+6.*min(1.,max(0.,(t-6)/4),max(0.,(19-t)/6))
            v = .3 if t<2. or t>4 else 0.
        truck_x = origin[0]+f*(dest[0]-origin[0])
        d.evaluation.append(dict(sim_time=t,position=[x,y,0.],truck=[truck_x,origin[1],3.14159],
                                 truck_phase=phase))
        d.ticks.append(dict(sim_time=t,scan_time=t,camera_frame=i,command=[v,0.],
                            path_id=0,step=2 if t<13. else 3))
    goal = [4.4,10.]
    def action(name,t):
        row = d.evaluation[round(10*t)-1]
        d.events.append(dict(sim_time=t,event=name,step=2,scan_time=t,pose=row['position'],
                             hazard=row['truck'][:2],hit_count=4,goal=goal,old_path=0,path_id=0,
                             original_goal=goal,camera_frame=round(10*t),probes=[list(dest)],
                             proof=dict(clear=True,points=1,scan_hits=0,depth_hits=0,scan_clear=1,
                                        depth_clear=0,clear_points=1,hit_points=0,clear_fraction=1.)))
    action('brake',2.)
    if revisit:
        action('resume',8.)
        return d
    action('blocked',4.)
    action('detour',4.1)
    action('reopened',12.5)
    truck_events.extend([dict(event='blocked',sim_time=3.,truck=dest),
                         dict(event='reversing',sim_time=10.,robot=[1.4,10.,0.]),
                         dict(event='returned',sim_time=12.)])
    d.vision.append(dict(sim_time=.2,step=2,kind='stack',initial_ready=True,xy=[4.4,10.9]))
    for idx,(t,step,points) in enumerate([
            (.3,2,[[4.4,3.15],goal]),
            (4.2,2,[[4.1,4.],[1.4,4.],[1.4,10.],goal]),
            (13.,3,[goal,[4.4,3.]])]):
        d.paths.append(dict(sim_time=t,path_id=idx,phase='approach',step=step,path=points,
                            pose=d.evaluation[round(10*t)-1]['position'],goal=points[-1]))
    return d


def dynamic_checks(d):
    checks = {}
    dynamics(d,checks,{})
    return checks


class MissionTests(unittest.TestCase):
    def test_revisit_requires_real_crossing_and_stop(self):
        d = fixture('revisit')
        self.assertTrue(all(dynamic_checks(d).values()))
        d.evaluation[22]['position'][1] += .02
        self.assertFalse(dynamic_checks(d)['stationary_hold'])
        d.evaluation[-1]['truck'][0] += 4.
        self.assertFalse(dynamic_checks(d)['forklift_changed_cart'])
        d.events[0]['scan_time'] = .25
        self.assertFalse(dynamic_checks(d)['brake_evidence'])

    def test_u4_does_not_credit_dynamic_claims(self):
        d = fixture('revisit')
        d.result['task'] = 'u4'
        d.events = []
        checks = dynamic_checks(d)
        self.assertTrue(all(checks.values()))
        self.assertNotIn('actual_encounter',checks)
        d.result['task'] = 'u5'
        self.assertFalse(dynamic_checks(d)['actual_encounter'])

    def test_detour_requires_same_goal_and_physical_return(self):
        d = fixture('detour')
        self.assertTrue(all(dynamic_checks(d).values()))
        d.paths[1]['goal'] = [3., 10.]
        self.assertFalse(dynamic_checks(d)['same_goal_reroute'])
        d.evaluation[159]['position'][0] = 1.4
        self.assertFalse(dynamic_checks(d)['main_return'])
        d.events[-1]['scan_time'] = 10.5
        self.assertFalse(dynamic_checks(d)['sensor_confirmed_clear'])

    def test_replan_before_first_translation(self):
        d = fixture('detour')
        proposal=dict(d.paths[0],path_id=10,sim_time=.2,pose=d.evaluation[1]['position'])
        d.paths.insert(0,proposal)
        d.ticks[1]["command"]=[0.,0.]
        self.assertTrue(all(dynamic_checks(d).values()))
        d.paths[1]['goal']=[3.,10.]
        self.assertFalse(dynamic_checks(d)['main_planned_before_trigger'])
        d=fixture('detour')
        d.paths.insert(0,proposal)
        d.ticks[1]["command"]=[0.,0.]
        d.paths[1]['path']=[[4.4,3.],[4.4,4.]]
        self.assertFalse(dynamic_checks(d)['main_planned_before_trigger'])

    def test_full_route_reissue_requires_same_goal_and_trigger_motion(self):
        d = fixture('detour')
        later = dict(d.paths[0],path_id=8,sim_time=.4,pose=d.evaluation[3]['position'])
        d.paths.insert(1,later)
        for t in d.ticks:
            if .4<=t['sim_time']<4.2:
                t['path_id']=8
        for e in d.events[:2]:
            e.update(old_path=8,path_id=8)
        self.assertTrue(all(dynamic_checks(d).values()))
        later['goal']=[0.,0.]
        self.assertFalse(dynamic_checks(d)['main_planned_before_trigger'])
        later['goal']=d.paths[0]['goal']
        d.ticks[9]['path_id']=0
        self.assertFalse(dynamic_checks(d)['main_planned_before_trigger'])
        d.ticks[9]['path_id']=8
        d.events[0]['path_id']=0
        self.assertFalse(dynamic_checks(d)['sustained_obstruction'])
        d.events[0]['path_id']=8
        d.evaluation[3]['position'][1]+= .09
        self.assertFalse(dynamic_checks(d)['main_planned_before_trigger'])
        d.evaluation[3]['position'][1]-= .09
        d.paths[0]['path']=[[4.4,3.15],[4.4,4.]]
        self.assertFalse(dynamic_checks(d)['main_planned_before_trigger'])

    def test_unrelated_trigger_and_early_release(self):
        d = fixture('detour')
        d.vision[0]['initial_ready'] = False
        self.assertFalse(dynamic_checks(d)['main_planned_before_trigger'])
        d.evaluation[57]['truck'][0] += .1
        self.assertFalse(dynamic_checks(d)['truck_held_until_release'])

    def test_physical_contact_and_reaudit(self):
        d = fixture('revisit')
        d.result['contact_reports'] = 1
        with tempfile.TemporaryDirectory() as folder:
            d.folder = Path(folder)
            checks, metrics = {}, {}
            physical(d, checks, metrics)
            self.assertFalse(checks['no_physical_contact'])
            physical(d, checks, metrics)
            d.evaluation[20]['position'] = d.evaluation[20]['truck']
            with self.assertRaises(ValueError):
                physical(d, checks, metrics)

    def test_finish_flag_alone_is_not_a_mission(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            report = dict(tag=path.name,task='u5',scene='revisit',args={},ok=True,phase='finish')
            (path/'result.json').write_text(json.dumps(report))
            self.assertFalse(check(path)['ok'])


def direct_control(mode):
    d = fixture('detour')
    truck = d.result['forklift']
    truck['control'] = d.result['args']['control'] = mode
    d.paths.pop(1)
    for v,t in zip(d.evaluation,d.ticks):
        v['position'][0] = 4.4
        if mode=='absent':
            v.update(truck=None,truck_phase='absent')
        elif v['sim_time']>=3.2:
            s = v['sim_time']
            v.update(truck=[4.44+2.12*min(1.,(s-3.2)/2.),7.,3.14159],
                     truck_phase='returned' if s>=5.2 else 'reversing')
            if s<5.8:
                t['command'] = [0.,0.]
    if mode=='absent':
        d.events.clear()
        truck.update(events=[],finished_crossing=False)
    else:
        truck['events'][-2]['sim_time']=3.2
        truck['events'][-1]['sim_time']=5.2
        d.events[1:] = [dict(d.events[-1],event='resume',sim_time=5.8,scan_time=5.8,camera_frame=58)]
    return d


class ControlAuditTests(unittest.TestCase):
    def test_absence_needs_no_brake_and_no_detour(self):
        d = direct_control('absent')
        a = dynamic_checks(d)
        self.assertTrue(all(a.values()),a)
        with tempfile.TemporaryDirectory() as folder:
            d.folder=Path(folder)
            checks,metrics = {},{}
            physical(d,checks,metrics)
            self.assertIsNone(metrics['min_truck_clearance_m'])
            records = (d.folder/'clearance.jsonl').read_text().splitlines()
            self.assertTrue(all(json.loads(r)['truck_clearance_m'] is None for r in records))
        d.events.append(dict(event='brake'))
        self.assertFalse(dynamic_checks(d)['no_false_brake'])
        d.evaluation[4]['truck']=[0.,0.,0.]
        self.assertFalse(dynamic_checks(d)['no_truck'])

    def test_temporary_requires_fresh_clear_and_short_hold(self):
        d = direct_control('temporary')
        a = dynamic_checks(d)
        self.assertTrue(all(a.values()),a)
        d.events[-1]['camera_frame'] -= 1
        self.assertFalse(dynamic_checks(d)['sensor_confirmed_clear'])
        d.result['forklift']['events'][-2]['sim_time'] = 3.5
        self.assertFalse(dynamic_checks(d)['short_incursion'])
        d.events.append(dict(event='detour',step=2,sim_time=6.))
        self.assertFalse(dynamic_checks(d)['no_reroute'])

    def test_sealed_requires_real_observation_and_no_passage(self):
        import numpy as np
        from sim.mission_controls import SIDE_BARRIER,prepare_scene
        d = fixture('detour')
        d.cfg = prepare_scene(d.cfg,'sealed')
        truck = d.result['forklift']
        d.result['args']['control']='sealed'
        d.result['reason']='当前已知通道不通，停车保留原目标'
        truck.update(control='sealed',finished_crossing=False,events=truck['events'][:2],
            barrier=dict(id=SIDE_BARRIER,collision_shapes=1,aabb_min=[-.5,6.76,0.],aabb_max=[2.265,7.24,1.30]))
        for row,tick in zip(d.evaluation,d.ticks):
            if row['sim_time']>4.:
                row.update(position=[4.4,4.,0.],truck=[4.44,7.,3.14159],truck_phase='blocked')
                tick.update(step=2,command=[0.,0.])
        d.paths=d.paths[:1]
        d.events[1]['map_id']=1
        d.events[2]['complete']=False
        d.events[-1]=dict(sim_time=18.5,step=2,event='failed',reason=d.result['reason'],
                          pose=[4.4,4.,0.],map_id=1)
        with tempfile.TemporaryDirectory() as tmp:
            d.folder=Path(tmp)
            raw = np.zeros((120,80),dtype=np.int8)
            raw[67,:23]=100
            np.save(d.folder/'grid.npy',raw)
            d.maps=[dict(file='grid.npy',map_id=1,width=80,height=120,origin=[0.,0.,0.],resolution=.1)]
            checks=dynamic_checks(d)
            self.assertTrue(all(checks.values()),checks)
            raw[:]=0
            np.save(d.folder/'grid.npy',raw)
            self.assertFalse(dynamic_checks(d)['observed_side_blockage'])
            d.result['forklift']['barrier']['collision_shapes']=0
            self.assertFalse(dynamic_checks(d)['physical_side_barrier'])
            d.events[2]['complete']=True
            self.assertFalse(dynamic_checks(d)['no_available_detour'])

    def test_no_relabeling_of_stationary_u4(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            result = dict(task='u4',scene='detour',args=dict(stationary=True))
            (folder/'result.json').write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                check(folder,also_u5=True)
            result['scene']='revisit'
            result['args']['stationary']=False
            (folder/'result.json').write_text(json.dumps(result))
            report=check(folder,also_u5=True)
            self.assertFalse(report['ok'])
            self.assertEqual(report['source_task'],'u4')
            self.assertEqual(report['task'],'u5')
            self.assertEqual(json.loads((folder/'result.json').read_text()),result)

    def test_side_connectivity_uses_original_leg_not_current_robot(self):
        import numpy as np
        from scripts.demo.score_online_mission import _side_history
        d=fixture('detour')
        with tempfile.TemporaryDirectory() as tmp:
            d.folder=Path(tmp)
            d.maps=[dict(file=f'{i}.npy',sim_time=t,map_id=i,width=80,height=120,
                         origin=[0.,0.,0.],resolution=.1) for i,t in enumerate((4.,9.,10.),1)]
            raw=np.zeros((120,80),dtype=np.int8)
            raw[67,:23]=-1
            for i in (1,2):
                np.save(d.folder/f'{i}.npy',raw)
            raw[:]=0
            np.save(d.folder/'3.npy',raw)
            truth={r['sim_time']:r for r in d.evaluation}
            d.tf=[dict(sim_time=t,map_pose=truth[t]['position']) for t in truth]
            d.paths[1]['phase']='scout'
            d.events[1]['map_id']=1
            metrics={}
            _side_history(d,d.events[1],d.paths[0]['goal'],truth,None,metrics)
            self.assertFalse(metrics['side_known_at_blockage'])
            self.assertTrue(metrics['side_discovery_observed'])
            self.assertEqual(metrics['side_connected_map_id'],3)
