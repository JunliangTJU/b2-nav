"""U5 detour controls owned by the scene. No input to navigation or perception."""
from copy import deepcopy

from sim.mission_forklift import MissionForklift, MissionForkliftMotion


CONTROLS = ('normal', 'absent', 'sealed', 'temporary')
SIDE_BARRIER = 'control_side_barrier'
SHORT_HOLD = .20


def _validate(cfg, control):
    if control not in CONTROLS:
        raise ValueError(f'Unknown mission control {control!r}')
    if control != 'normal' and cfg['forklift_crossing']['mode'] != 'detour':
        raise ValueError('Only the detour warehouse supports U5 controls')


def prepare_scene(cfg, control, *, enclose=False):
    """Return a private layout for USD construction or independent offline scoring."""
    _validate(cfg, control)
    scene = deepcopy(cfg)
    if control == 'sealed':
        # Meet the middle carton on the rack. Extend into the wall at the
        # opposite end, leaving the main lane and the view of the bins intact.
        middle = next(p for p in scene['warehouse_props'] if p['id']=='center_goods_2')
        east = middle['position'][0] - middle['size_m'][0]/2
        west = scene['forklift_crossing']['side_zone'][0] - .50
        if any(p['id']==SIDE_BARRIER for p in scene['warehouse_props']):
            raise ValueError('Duplicate control barrier')
        scene['warehouse_props'].append(dict(id=SIDE_BARRIER, category='barrier',
            position=[(east+west)/2, middle['position'][1], scene['scene']['floor_z']],
            size_m=[east-west,.48,1.30], color=[.92,.35,.09]))
        if enclose:
            # The generic warehouse also opens into neighbouring aisles
            # beyond the shelving. Close these physically for this *control*
            # only, without telling the robot about either partition.
            right = max(p['position'][0]+p['size_m'][0]/2 for p in scene['warehouse_props'])
            for label,x in (('west',west-.06),('east',right+.06)):
                scene['warehouse_props'].append(dict(id='perimeter_'+label,category='barrier',
                    position=[x,middle['position'][1],scene['scene']['floor_z']],
                    size_m=[.12,16.,1.30],color=[.74,.79,.83]))
    return scene


class AbsentTruck:
    """No USD prim or collider, and no fabricated truck poses in evaluation."""
    last_pose = None
    phase = 'absent'

    def __init__(self):
        self.data = dict(mode='detour',control='absent',phase=self.phase,events=[],
                         start_time=None,end_time=None,contact_reports=0,
                         finished_crossing=False,min_clearance_m=None,samples=[])

    def advance(self, now, *, step, robot, has_plan):
        pass

    def observe(self, now, robot, command):
        pass

    def close(self):
        pass


class TemporaryMotion(MissionForkliftMotion):
    """Use the same physical entry, then back out regardless of JetBot progress."""

    def _check_passage(self, now, robot):
        if now-self.start_time < self.delay+self.duration+SHORT_HOLD:
            return
        self.reverse_at = now-self.start_time
        self.total_T = self.reverse_at+self.duration
        self.data['end_time'] = now+self.duration
        self._transition('reversing', now, robot, hold_s=SHORT_HOLD)


def make_truck(cfg, root, floor_z, control):
    _validate(cfg, control)
    if control == 'absent':
        return AbsentTruck()
    spec = cfg['forklift_crossing']
    truck = MissionForklift(spec,root,floor_z)
    if control == 'temporary':
        # The constructor has built the original USD at the original starting
        # pose. Replace only the scene clock; keep the contact subscription.
        truck.motion = TemporaryMotion(spec)
        truck.motion.data = truck.data
    if control != 'normal':
        truck.data['control'] = control
    return truck
