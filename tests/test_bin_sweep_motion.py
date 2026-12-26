"""Synthetic, in-memory 60 Hz traces for the second-station physical audit."""
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.demo import check_bin_sweep as audit


def trace(mode="lock",sign=1):
    data={k:[] for k in "ticks tf evaluation maps events paths vision staging bin_sweep".split()}
    data["maps"].append(dict(sim_time=1/60,stamp_s=1/60,map_id=1))

    def angle(i):
        if mode=="direct":
            return 0.
        if mode=="full":
            return .75*min(480,max(i-8,0))
        # A target causes a stop, alignment back to the captured bearing, and
        # either a lock or a resumed sweep with a second, distinct target.
        if i<74:
            return .75*min(56,max(i-8,0))
        if i<124:
            return 42.-.75*min(16,max(i-74,0))
        return 30.+.75*min(90,i-124)

    for i in range(1,541):
        t=i/60
        yaw=math.remainder(sign*math.radians(angle(i)),math.tau)
        w=sign*math.radians(angle(i+1)-angle(i))*60
        phase="observe"
        if mode=="full" and 7<=i<496:
            phase="bin_sweep" if i<488 else "bin_wait"
        if mode in ("lock","resume"):
            if 7<=i<64 or (mode=="resume" and 110<=i<214):
                phase="bin_sweep"
            elif 64<=i<74 or 214<=i<224:
                phase="bin_stop"
            elif 74<=i<91 or 224<=i<229:
                phase="turn"
        data["ticks"].append(dict(sim_time=t,step=2,phase=phase,command=[0.,w],
            measured=[0.,w if i!=74 else 0.],control_id=None,camera_frame=i))
        data["tf"].append(dict(sim_time=t,map_id=1,map_pose=[0.,0.,yaw]))
        data["evaluation"].append(dict(sim_time=t,position=[0.,0.,yaw]))

    def event(i,name,phase="observe",**fields):
        data["events"].append(dict(event=name,sim_time=i/60,step=2,phase=phase,**fields))

    def stage(i,seq,at):
        for name in ("request","reply"):
            data["staging"].append(dict(event=name,seq=seq,sim_time=i/60,frame=i))
        event(i,"stage_choice",seq=seq,yaw=data["tf"][i-1]["map_pose"][2])
        event(i,"choose","search")
        event(at,"arrival","search")
        event(at+2,"stationary")

    def observe(i,accepted=False,ready=False):
        decision="ACCEPT" if accepted else "NO_MATCH"
        call_id=len(data["vision"])+1
        event(i,"vision",call_id=call_id,decision=decision)
        data["vision"].append(dict(sim_time=i/60,step=2,kind="single",stage="initial",
            decision=decision,call_id=call_id,pose=data["tf"][i-1]["map_pose"],
            xy=[1.5,.5] if accepted else None,rendering_frame=i,initial_ready=ready))

    def lock(i):
        observe(i-4,True)
        observe(i-2,True)
        observe(i,True,True)
        event(i,"selected","approach",target=[1.5,.5])

    def record(i,name,**fields):
        data["bin_sweep"].append(dict(event=name,sim_time=i/60,sweep=1,stage_seq=1,map_id=1,
            pose=data["tf"][i-1]["map_pose"],progress_deg=angle(i),**fields))

    def ask(seq,i,j,yaw=None):
        stamp=dict(seq=seq,id=seq,frame=i,capture_s=i/60)
        record(i,"request",yaw_deg=sign*angle(i),**stamp)
        record(j,"reply",action="scan" if yaw is None else "target",yaw_deg=yaw,
               chunks=8,first_content_s=.2,wall_s=2.,transport="sse",response={"backend":"api"},**stamp)

    def look(i,seq,yaw):
        record(i,"settled",seq=seq,yaw_deg=yaw)
        event(i,"look","turn",yaw=math.radians(yaw))
        event(i+18,"stationary")

    stage(1,1,2)
    if mode=="direct":
        lock(9)
        return data
    observe(5)
    observe(7)
    record(7,"start",turn_sign=sign,call_id=2)
    if mode=="full":
        for seq,i in enumerate(range(40,480,70),1):
            ask(seq,i,i+8)
        record(496,"final_look",yaw_deg=0.)
        event(496,"look","turn",yaw=0.)
        event(500,"stationary")
        observe(504)
        observe(506)
        record(506,"exhausted",call_id=4)
        stage(506,2,520)
        lock(536)
    else:
        ask(1,40,64,sign*30.)
        record(64,"commit",seq=1,yaw_deg=sign*30.)
        look(74,1,sign*30.)
        if mode=="resume":
            observe(106)
            observe(110)
            record(110,"resume",call_id=4)
            ask(2,152,161,sign*33.)
            record(161,"rejected",seq=2,yaw_deg=sign*33.)
            ask(3,190,214,sign*97.5)
            record(214,"commit",seq=3,yaw_deg=sign*97.5)
            look(224,3,sign*97.5)
            lock(252)
            record(252,"locked",call_id=7)
        else:
            lock(110)
            record(110,"locked",call_id=5)
    return data


def run(data):
    with patch.object(audit,"rows",side_effect=lambda folder,name:data[name]), \
         patch.object(Path,"exists",return_value="bin_sweep" in data):
        return audit.check_bin_sweep(Path("synthetic"))


class TestBinSweep(unittest.TestCase):
    def test_direct_lock_and_early_switch(self):
        data=trace("direct")
        del data["bin_sweep"]
        result=run(data)
        self.assertTrue(result["ok"],result)
        self.assertTrue(result["metrics"]["first_view_lock"])
        data=trace("full")
        del data["bin_sweep"]
        self.assertEqual(run(data)["failed"],["bin_no_early_switch"])

    def test_lock_on_new_frames_after_reverse(self):
        for sign in (-1,1):
            result=run(trace(sign=sign))
            self.assertTrue(result["ok"],result)
            sweep=result["metrics"]["sweeps"][0]
            self.assertAlmostEqual(sweep["physical_deg"],30.)
            self.assertAlmostEqual(sweep["max_physical_deg"],42.)
            self.assertEqual(sweep["relooks"][0]["frames"],[106,108,110])
            self.assertEqual(sweep["replies_while_turning"],1)

    def test_resume_and_repeated_clue(self):
        data=trace("resume")
        result=run(data)
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["metrics"]["sweeps"][0]["rejected"],1)
        for row in data["bin_sweep"]:
            if row["event"] in ("reply","rejected") and row["seq"]==2:
                row["yaw_deg"]=49.
        self.assertEqual(run(data)["failed"],["bin_response_order"])

    def test_full_coverage_and_staging_frame(self):
        data=trace("full",-1)
        result=run(data)
        self.assertTrue(result["ok"],result)
        self.assertAlmostEqual(result["metrics"]["sweeps"][0]["physical_deg"],360.)
        data["staging"][-2]["frame"]=504
        self.assertEqual(run(data)["failed"],["bin_frame_alignment"])

    def test_must_rotate_physically_and_cover_all_views(self):
        data=trace("full")
        # SLAM alone cannot prove a revolution.
        for row in data["evaluation"]:
            row["position"][2]=0.
        self.assertEqual(run(data)["failed"],["bin_full_coverage"])
        data=trace("full")
        for r in data["bin_sweep"]:
            if r.get("seq") in (3,4) and r["event"]=="reply":
                r["event"]="error"
        self.assertEqual(run(data)["failed"],["bin_full_coverage"])

    def test_unreliable_alignment_does_not_pass(self):
        data=trace()
        data["ticks"][39]["camera_frame"]-=1
        self.assertEqual(run(data)["failed"],["bin_frame_alignment"])
        data=trace()
        data["bin_sweep"][2]["frame"]-=1
        self.assertEqual(run(data)["failed"],["bin_response_order"])
        data=trace()
        data["bin_sweep"][2]["progress_deg"]+=2.
        self.assertEqual(run(data)["failed"],["bin_progress"])
        data=trace()
        for tick in data["ticks"]:
            tick["command"]=[0.,0.]
        self.assertEqual(run(data)["failed"],["bin_async"])

    def test_no_translation_replanning_or_physical_drift(self):
        data=trace()
        data["ticks"][39]["command"][0]=.1
        self.assertEqual(run(data)["failed"],["bin_in_place"])
        data=trace()
        data["paths"].append(dict(step=2,sim_time=1.,requested_at=.95))
        self.assertEqual(run(data)["failed"],["bin_in_place"])
        data=trace()
        data["evaluation"][44]["position"][0]=.03
        self.assertEqual(run(data)["failed"],["bin_in_place"])

    def test_trigger_and_relook_evidence(self):
        data=trace()
        data["vision"][1]["decision"]="API_ERROR"
        next(e for e in data["events"] if e.get("call_id")==2)["decision"]="API_ERROR"
        self.assertEqual(run(data)["failed"],["bin_trigger"])
        data=trace()
        data["vision"][-2]["xy"]=[8.,1.]
        self.assertEqual(run(data)["failed"],["bin_three_fresh_frames"])
        data=trace()
        data["bin_sweep"][-1]["call_id"]-=1
        self.assertEqual(run(data)["failed"],["bin_relook"])

    def test_stale_relook_exposure_even_with_matching_tick(self):
        data=trace()
        data["ticks"][105]["camera_frame"]=data["vision"][2]["rendering_frame"]=92
        self.assertEqual(run(data)["failed"],["bin_relook"])

    def test_cancelled_reverse_angle_is_not_extra_coverage(self):
        data=trace("full")
        # Equal clockwise and counter-clockwise motions add to 360 degrees
        # in absolute terms, but only one half of the room was observed.
        for i,(pose,tf) in enumerate(zip(data["evaluation"],data["tf"]),1):
            if i>248:
                pose["position"][2]*=-1.
                tf["map_pose"][2]*=-1.
        for r in data["bin_sweep"]:
            if r["progress_deg"]>180.:
                r["progress_deg"]=360.-r["progress_deg"]
                if r["event"]=="request":
                    r["yaw_deg"]=r["progress_deg"]
        self.assertEqual(run(data)["failed"],["bin_full_coverage"])


if __name__=="__main__":
    unittest.main()
