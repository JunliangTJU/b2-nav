"""Independent offline scoring for the optional revisit shuttle (world trace only)."""
import math
from sim.forklift_crossing import footprint_gap

PHASES = ('ready','crossing','dwell_b','returning','dwell_a','final_crossing','parked')
EPS = 1.e-6


def _score_clock(samples, truck, first, stamps, cfg, dt, checks, metrics, profile=None):
    """Integrate the commanded speed over each recorded physics interval.

    The camera and physics samples need not land on an endpoint. Integrating
    the overlap also checks the fractional steps immediately after each dwell.
    """
    a,b = cfg['waypoints']
    speed = profile['cruise_mps'] if profile else cfg['speed_mps']
    distance = math.dist(a,b)
    duration = distance/speed
    ux,uy = (b[0]-a[0])/distance,(b[1]-a[1])/distance
    start = stamps['crossing']+cfg['initial_delay_s']
    if profile:
        # Derive the switch from the configured *distance*, not a fraction
        # of time or the observed phase boundaries.
        slow_m = distance*profile['approach_fraction']
        switch = start+(distance-slow_m)/speed
        first_end = switch+slow_m/profile['approach_mps']
        metrics.update(shuttle_speed_profile=dict(profile),shuttle_slow_start_s=switch)
    speed_ok = all(abs(cur['sim_time']-prev['sim_time']-dt)<EPS
                   for prev,cur in zip(samples,samples[1:]))
    timing_ok = True
    legs = []
    for k,(phase,finish,sign) in enumerate((('crossing','dwell_b',1),('returning','dwell_a',-1),
                                            ('final_crossing','parked',1))):
        begin = start+k*(duration+.4)
        end = begin+duration
        if profile:
            begin = start if not k else first_end+.4+(k-1)*(duration+.4)
            end = first_end if not k else begin+duration
        timing_ok &= (k==0 or -EPS<=stamps[phase]-begin<dt+EPS) and -EPS<=stamps[finish]-end<dt+EPS
        travel = 0.
        # Departure can precede the first recorded sample of this phase by
        # part of a tick. Include the motion since the previous dwell sample.
        for i in range(first[phase]+(1 if k==0 else 0),first[finish]+1):
            before,after = samples[i-1],samples[i]
            elapsed = max(0.,min(end,after['sim_time'])-max(begin,before['sim_time']))
            expected = sign*speed*elapsed
            if profile and k==0:
                slow_s = max(0.,min(end,after['sim_time'])-max(switch,before['sim_time']))
                expected += (profile['approach_mps']-speed)*slow_s
            dx,dy = (v-u for u,v in zip(before['truck'][:2],after['truck'][:2]))
            speed_ok &= abs(dx-ux*expected)<EPS and abs(dy-uy*expected)<EPS
            travel += math.hypot(dx,dy)
        speed_ok &= abs(travel-distance)<EPS
        legs.append(dict(phase=phase,start_s=stamps[phase],arrival_s=stamps[finish],
                         distance_m=travel,scheduled_start_s=begin,scheduled_arrival_s=end))
    stops = [e for e in truck['events'] if e['event'].startswith('safety_')]
    checks['shuttle_clock'] = bool(timing_ok)
    checks['shuttle_speed'] = bool(speed_ok)
    checks['shuttle_no_safety_stops'] = (not stops and truck.get('safety_wait_s')==0.
        and truck.get('guard_m','missing') is None and speed_ok and timing_ok)
    metrics.update(shuttle_legs=legs,shuttle_dwell_b_s=stamps['returning']-stamps['dwell_b'],
        shuttle_dwell_a_s=stamps['final_crossing']-stamps['dwell_a'],
        shuttle_distance_m=sum(leg['distance_m'] for leg in legs),
        shuttle_safety_wait_s=truck.get('safety_wait_s'),
        shuttle_stops=sum(e['event']=='safety_stop' for e in stops),shuttle_parked_s=stamps['parked'],
        shuttle_elapsed_s=stamps['parked']-stamps['crossing'],shuttle_close_stop=True)


def score_shuttle(d, phases, checks, metrics):
    """Reconstruct the three legs from the 60 Hz trace instead of the motion clock."""
    cfg, result, samples = d.cfg['forklift_crossing'], d.result, d.evaluation
    truck = result['forklift']
    close = result['args'].get('close_stop',False)
    moving = result['args'].get('moving_pass',False)
    profile = cfg['moving_pass'] if moving else None
    if moving or truck.get('moving_pass'):
        checks['shuttle_profile'] = (moving is True and close is True and truck.get('moving_pass') is True
            and truck.get('speed_profile')==profile and truck.get('speed_mps')==profile['cruise_mps'])
        from scripts.demo.encounter_report import Trace
        passage = Trace.from_records(d).moving_pass()
        metrics['moving_pass'] = passage
        checks['moving_pass'] = passage['passed']
        checks.update({'moving_'+key:ok for key,ok in passage['checks'].items()})
    hold_b,hold_a = (.4,.4) if close else (3.,1.)
    checks['shuttle_enabled'] = (result['args'].get('shuttle') is True and truck.get('shuttle') is True
        and type(close) is bool and truck.get('close_stop',False) is close
        and result['scene']=='revisit' and not result['args'].get('stationary')
        and result['args'].get('control','normal')=='normal')
    checks['shuttle_full_round_trip'] = tuple(phases)==PHASES
    if not checks['shuttle_full_round_trip']:
        return
    a,b = cfg['waypoints']
    length,width = cfg['size'][:2]
    speed,dt = (profile['cruise_mps'] if profile else cfg['speed_mps']),result['dt']
    dx,dy = b[0]-a[0],b[1]-a[1]
    total = math.hypot(dx,dy)
    yaw = math.atan2(dy,dx)
    ux,uy = dx/total,dy/total
    first = {s['truck_phase']:i for i,s in reversed(list(enumerate(samples)))}
    stamps = {k:samples[i]['sim_time'] for k,i in first.items()}
    events = [(e['event'],e['sim_time']) for e in truck['events'] if e['event'] in PHASES]
    checks['shuttle_timing'] = (events==[(k,stamps[k]) for k in PHASES[1:]]
        and truck['start_time']==stamps['crossing'] and truck['end_time']==stamps['parked']
        and truck['dwell_b_s']==hold_b and truck['dwell_a_s']==hold_a
        and truck['speed_mps']==speed and truck['guard_m']==(None if close else .30))
    dwell_b = stamps['returning']-stamps['dwell_b']
    dwell_a = stamps['final_crossing']-stamps['dwell_a']
    checks['shuttle_dwells'] = (hold_b-EPS<=dwell_b<=hold_b+dt+EPS and hold_a-EPS<=dwell_a<=hold_a+dt+EPS)
    checks['shuttle_holds'] = all(math.dist(s['truck'][:2],xy)<EPS
        for key,xy in (('ready',a),('dwell_b',b),('dwell_a',a),('parked',b))
        for s in samples if s['truck_phase']==key)
    checks['shuttle_heading'] = all(abs(math.remainder(s['truck'][2]-yaw,math.tau))<EPS for s in samples)
    # This also covers an early advance to station 3: the first actual return
    # image, and every verification image, must already show the final parking.
    revisit = [r for r in d.vision if r.get('step')==3 and r.get('stage') in ('initial','verification')]
    checks['shuttle_cart_change_visible'] = (bool(revisit) and
        all(r['sim_time']>=stamps['parked'] for r in revisit) and
        all(e['truck_phase']=='ready' for t,e in zip(d.ticks,samples) if t['step']==1))

    if close:
        _score_clock(samples,truck,first,stamps,cfg,dt,checks,metrics,profile)
        return

    legs,holds = [],[]
    speed_ok = guard_ok = True
    for phase,finish,origin,target,sign in (
            ('crossing','dwell_b',a,b,1),('returning','dwell_a',b,a,-1),
            ('final_crossing','parked',a,b,1)):
        lo,hi = first[phase],first[finish]
        travel = wait = 0.
        holding = False
        min_gap = math.inf
        speed_ok &= math.dist(samples[lo]['truck'][:2],origin)<EPS
        for i in range(lo+1,hi+1):
            before,after = samples[i-1],samples[i]
            prev,cur = before['truck'],after['truck']
            t = after['sim_time']
            vx,vy = cur[0]-prev[0],cur[1]-prev[1]
            advance = sign*(ux*vx+uy*vy)
            travel += math.hypot(vx,vy)
            speed_ok &= abs(vx*uy-vy*ux)<EPS and advance>=-EPS
            remaining = math.dist(prev[:2],target)
            request = min(remaining,speed*dt)
            # The scene consumes the robot pose at the end of the previous
            # physics step. Before departure, check the full lane. Thereafter
            # check the exact box swept over the next requested step.
            reach = remaining if math.dist(prev[:2],origin)<EPS else request
            center = (prev[0]+sign*ux*reach/2,prev[1]+sign*uy*reach/2,yaw)
            gap = footprint_gap(before['position'],center,length+reach,width)
            if advance<EPS and remaining>EPS:
                guard_ok &= gap<.30+EPS
                wait += dt
                if not holding:
                    holds.append(('safety_stop',t))
                    holding = True
            else:
                if holding:
                    holds.append(('safety_resume',t))
                    holding = False
                guard_ok &= gap>=.30-EPS
                speed_ok &= abs(advance-request)<EPS
                min_gap = min(min_gap,gap)
        speed_ok &= abs(travel-total)<EPS
        legs.append(dict(phase=phase,start_s=stamps[phase],arrival_s=stamps[finish],
                         distance_m=travel,safety_wait_s=wait,
                         min_guard_gap_m=min_gap if math.isfinite(min_gap) else None))
    actual = [(e['event'],e['sim_time']) for e in truck['events'] if e['event'].startswith('safety_')]
    wait = sum(leg['safety_wait_s'] for leg in legs)
    checks['shuttle_speed'] = bool(speed_ok)
    checks['shuttle_guard'] = bool(guard_ok and actual==holds and abs(truck['safety_wait_s']-wait)<EPS)
    metrics.update(shuttle_legs=legs,shuttle_dwell_b_s=dwell_b,shuttle_dwell_a_s=dwell_a,
        shuttle_distance_m=sum(leg['distance_m'] for leg in legs),shuttle_safety_wait_s=wait,
        shuttle_stops=len(holds)//2,shuttle_parked_s=stamps['parked'])
