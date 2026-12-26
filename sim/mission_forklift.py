"""Scene-side forklift motion for the revisit and detour warehouse missions.

Robot ground truth gates the scene only. No route or control command is issued here.
"""
import math

from sim.forklift_crossing import ForkliftCrossing, footprint_gap


def _vector(values, count):
    result = tuple(float(v) for v in values)
    if len(result) != count or not all(map(math.isfinite, result)):
        raise ValueError(f'Expected {count} finite coordinates')
    return result


def _zone(values):
    x0, y0, x1, y1 = _vector(values, 4)
    if x0 >= x1 or y0 >= y1:
        raise ValueError('Expected [xmin, ymin, xmax, ymax] with positive area')
    return x0, y0, x1, y1


def _inside(zone, robot):
    return zone[0] <= robot[0] <= zone[2] and zone[1] <= robot[1] <= zone[3]


class MissionForkliftMotion:
    """The same simulation-time state machine runs with or without Isaac."""

    def __init__(self, config):
        self.mode = config['mode']
        if self.mode not in ('revisit', 'detour') or config['trigger_step'] != 2:
            raise ValueError('Mission forklifts require revisit or detour on step 2')
        self.origin, self.destination = (_vector(p, 2) for p in config['waypoints'])
        dx, dy = (b - a for a, b in zip(self.origin, self.destination))
        self.yaw = math.atan2(dy, dx)
        speed = float(config['speed_mps'])
        self.delay = float(config['initial_delay_s'])
        self.min_travel = float(config['min_travel_m'])
        distance = math.hypot(dx, dy)
        if not all(math.isfinite(v) and v > 0 for v in (speed, self.min_travel, distance)):
            raise ValueError('Speed, travel threshold and route length must be positive')
        if not math.isfinite(self.delay) or self.delay < 0:
            raise ValueError('Invalid initial delay')
        self.duration = distance / speed
        self.trigger_zone = _zone(config['trigger_zone'])
        if self.mode == 'detour':
            self.side_zone = _zone(config['side_zone'])
            self.release_zone = _zone(config['release_zone'])
        self.start_time = self.plan_origin = self.side_entry = self.reverse_at = None
        # A blockage has no scheduled end. Only an observed passage sets that time.
        self.total_T = self.delay + self.duration if self.mode == 'revisit' else math.inf
        self.data = dict(mode=self.mode, phase='ready', events=[], heading_rad=self.yaw,
                         trigger_step=2, start_time=None, end_time=None)

    @property
    def phase(self):
        return self.data['phase']

    def _event(self, event, now, robot, **details):
        elapsed = now - self.start_time if self.start_time is not None else None
        self.data['events'].append(dict(event=event, phase=self.phase, sim_time=now,
                                        elapsed_s=elapsed, step=self.step, robot=list(robot),
                                        truck=list(self.pose_at(elapsed or 0.)), **details))

    def _transition(self, phase, now, robot, **details):
        self.data['phase'] = phase
        self._event(phase, now, robot, **details)

    def _try_start(self, now, robot, step, has_plan):
        if step != 2 or not has_plan:
            return
        if self.plan_origin is None:
            self.plan_origin = robot[:2]
            self._event('plan_ready', now, robot)
        # Net displacement excludes rotations, accumulated jitter and API wait time.
        travel = math.dist(robot[:2], self.plan_origin)
        if travel < self.min_travel or not _inside(self.trigger_zone, robot):
            return
        self.start_time = self.data['start_time'] = now
        if self.mode == 'revisit':
            self.data['end_time'] = now + self.total_T
        self._transition('crossing', now, robot, travel_m=travel)

    def _check_passage(self, now, robot):
        if self.side_entry is None:
            if _inside(self.side_zone, robot) and not _inside(self.release_zone, robot):
                self.side_entry = now, robot[1]
                self._event('side_entered', now, robot)
            return
        if robot[1] < self.side_zone[3] and not _inside(self.side_zone, robot):
            # The robot left through a side or the southern junction, not the north end.
            self.side_entry = None
            self._event('side_abandoned', now, robot)
            return
        entered_at, entry_y = self.side_entry
        if (now > entered_at and robot[1] > entry_y and robot[1] >= self.side_zone[3]
                and _inside(self.release_zone, robot)):
            self.reverse_at = now - self.start_time
            self.total_T = self.reverse_at + self.duration
            self.data['end_time'] = now + self.duration
            self._transition('reversing', now, robot, side_entered_at=entered_at)

    def advance(self, now, *, step, robot, has_plan):
        """Consume one physics sample. Both search moves and direct drives can start it."""
        now = float(now)
        if not math.isfinite(now):
            raise ValueError('Invalid physics time')
        self.step = step
        robot = _vector(robot, 3)
        if self.phase == 'ready':
            self._try_start(now, robot, step, has_plan)
        if self.start_time is None:
            return self.pose_at(0.)
        elapsed = now - self.start_time
        if self.phase == 'crossing' and elapsed >= self.delay + self.duration:
            self._transition('parked' if self.mode == 'revisit' else 'blocked', now, robot)
        if self.phase == 'blocked' and step == 2:
            self._check_passage(now, robot)
        if self.phase == 'reversing' and elapsed >= self.total_T:
            self._transition('returned', now, robot)
        return self.pose_at(elapsed)

    def pose_at(self, elapsed):
        """Interpolate along a single axis. The forks face the same way even in reverse."""
        if self.reverse_at is not None and elapsed >= self.reverse_at:
            fraction = (self.total_T - elapsed) / self.duration
        else:
            fraction = (elapsed - self.delay) / self.duration
        if fraction <= 0:
            return *self.origin, self.yaw
        if fraction >= 1:
            return *self.destination, self.yaw
        x, y = (a + (b - a) * fraction for a, b in zip(self.origin, self.destination))
        return x, y, self.yaw


def swept_gap(robot, before, after, length, width):
    """Exact swept box on the single straight shuttle axis, forks included."""
    center = ((before[0]+after[0])/2, (before[1]+after[1])/2, before[2])
    return footprint_gap(robot,center,length+math.dist(before[:2],after[:2]),width)


class ShuttleMotion(MissionForkliftMotion):
    """Optional A→B, reverse to A, then finish at B. No navigation feedback."""

    DWELL_B = 3.
    DWELL_A = 1.
    GUARD_M = .30

    def __init__(self, config, *, shuttle=True):
        profile = config['moving_pass'] if shuttle=='moving' else None
        if profile is not None:
            cruise, slow, part = (float(profile[k]) for k in
                                  ('cruise_mps','approach_mps','approach_fraction'))
            if not (0 < slow < cruise < math.inf and 0 < part < 1.):
                raise ValueError('Invalid moving pass profile')
            config = dict(config,speed_mps=cruise)
        super().__init__(config)
        self.first_duration = self.duration
        if profile is not None:
            self.slow_at = self.duration * (1.-part)
            self.first_duration = self.slow_at + self.duration * part * cruise / slow
            self.data.update(moving_pass=True,speed_profile=dict(profile))
        if shuttle is not True and shuttle not in ('close','moving'):
            raise ValueError('Invalid shuttle mode')
        self.close_stop = shuttle in ('close','moving')
        if self.close_stop:
            self.DWELL_A = self.DWELL_B = .4
        if self.mode!='revisit':
            raise ValueError('The shuttle requires the revisit warehouse')
        self.length,self.width,_ = _vector(config['size'],3)
        if min(self.length,self.width)<=0:
            raise ValueError('Invalid shuttle dimensions')
        self.fraction = 0.
        self.previous = self.until = self.wait_since = None
        self.total_T = math.inf
        self.data.update(shuttle=True,dwell_b_s=self.DWELL_B,dwell_a_s=self.DWELL_A,
                         guard_m=self.GUARD_M,speed_mps=config['speed_mps'],safety_wait_s=0.)
        if self.close_stop:
            self.data.update(close_stop=True,guard_m=None)

    def _pose(self, fraction):
        if fraction<=0:
            return *self.origin,self.yaw
        if fraction>=1:
            return *self.destination,self.yaw
        x,y = (a+(b-a)*fraction for a,b in zip(self.origin,self.destination))
        return x,y,self.yaw

    def pose_at(self, elapsed):
        # The safety gate can suspend the scene clock. Both the event logger
        # and the USD adapter request the pose at the last applied tick.
        return self._pose(self.fraction)

    def _clock(self, now, robot):
        """After triggering, only simulation time controls the truck. Robot pose is logged."""
        elapsed = now-self.start_time-self.delay
        span = self.duration
        back = self.first_duration+self.DWELL_B
        final = back+span+self.DWELL_A
        if elapsed<self.first_duration:
            phase, fraction = 'crossing', max(0.,elapsed/span)
            if self.data.get('moving_pass') and elapsed>self.slow_at:
                remaining=(self.first_duration-elapsed)/(self.first_duration-self.slow_at)
                fraction=1.-self.data['speed_profile']['approach_fraction']*remaining
        elif elapsed<back:
            phase, fraction = 'dwell_b', 1.
        elif elapsed<back+span:
            phase, fraction = 'returning', 1.-(elapsed-back)/span
        elif elapsed<final:
            phase, fraction = 'dwell_a', 0.
        elif elapsed<final+span:
            phase, fraction = 'final_crossing', (elapsed-final)/span
        else:
            phase, fraction = 'parked', 1.
            self.total_T = now-self.start_time
            self.data['end_time'] = now
        self.fraction = fraction
        if phase!=self.phase:
            self._transition(phase,now,robot)
        return self._pose(self.fraction)

    def advance(self, now, *, step, robot, has_plan):
        now = float(now)
        if not math.isfinite(now) or self.previous is not None and now<self.previous:
            raise ValueError('Invalid physics time')
        robot = _vector(robot,3)
        self.step = step
        last,self.previous = self.previous,now
        if self.phase=='ready':
            self._try_start(now,robot,step,has_plan)
            # End time is unknown until all three guarded legs have finished.
            self.data['end_time'] = None
            return self._pose(0.)
        if self.phase=='parked':
            return self._pose(1.)
        if self.close_stop:
            return self._clock(now,robot)
        if self.phase in ('dwell_b','dwell_a'):
            if now>=self.until:
                self._transition('returning' if self.phase=='dwell_b' else 'final_crossing',now,robot)
            return self._pose(self.fraction)
        dt = now-max(last,self.start_time+self.delay)
        if dt<=0:
            return self._pose(self.fraction)

        reverse = self.phase=='returning'
        target = 0. if reverse else 1.
        next_fraction = min(1.,max(0.,self.fraction+(-dt if reverse else dt)/self.duration))
        # If JetBot is already crossing, let it exit the lane before leaving
        # either bay. Once moving, guard every swept segment, including forks.
        leaving = self.fraction==(1.-target)
        check_to = target if leaving else next_fraction
        gap = swept_gap(robot,self._pose(self.fraction),self._pose(check_to),self.length,self.width)
        if gap<self.GUARD_M:
            self.data['safety_wait_s'] += dt
            if self.wait_since is None:
                self.wait_since = last
                self._event('safety_stop',now,robot,gap_m=gap)
            return self._pose(self.fraction)
        self.fraction = next_fraction
        if self.wait_since is not None:
            self._event('safety_resume',now,robot,wait_s=last-self.wait_since,gap_m=gap)
            self.wait_since = None
        if self.fraction==target:
            if self.phase=='crossing':
                self.until = now+self.DWELL_B
                self._transition('dwell_b',now,robot)
            elif self.phase=='returning':
                self.until = now+self.DWELL_A
                self._transition('dwell_a',now,robot)
            else:
                self.total_T = now-self.start_time
                self.data['end_time'] = now
                self._transition('parked',now,robot)
        return self._pose(self.fraction)


class MissionForklift(ForkliftCrossing):
    """Use the original USD, contact subscription, clearance samples and pass criteria."""

    def __init__(self, config, asset_root, floor_z, *, shuttle=False):
        # KinematicObstacle.__init__ calls update(0) and therefore pose_at immediately.
        self.motion = ShuttleMotion(config,shuttle=shuttle) if shuttle else MissionForkliftMotion(config)
        if shuttle=='moving':
            config=dict(config,speed_mps=self.motion.data['speed_mps'])
        super().__init__(config, asset_root, floor_z)
        self.data.update(self.motion.data)
        self.motion.data = self.data
        self.total_T = self.motion.total_T

    @property
    def phase(self):
        return self.motion.phase

    def trigger(self, step, now):
        """Submitting a goal alone cannot launch a mission forklift."""

    def pose_at(self, sim_time):
        return self.motion.pose_at(sim_time)

    def advance(self, now, *, step, robot, has_plan):
        self.motion.advance(now, step=step, robot=robot, has_plan=has_plan)
        self.start_time = self.motion.start_time
        self.total_T = self.motion.total_T
        if self.start_time is not None:
            self.update(now - self.start_time)
