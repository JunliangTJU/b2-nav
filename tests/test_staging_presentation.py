"""Offline, synthetic tests for the second-stop VLM presentation."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from PIL import Image, ImageChops

from scripts.demo.incremental_gallery import IncrementalGallery
from scripts.demo.render_incremental import (IncrementalTimeline, band_polygon,
    online, staging_events, staging_map, staging_panel)


class StagingPresentationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/'slam'/'inc_oneway_20261223_123456_654321'
        self.folder.mkdir(parents=True)
        self.images = self.folder.parents[1]/'navigation'/(self.folder.name+'_semantic')
        self.images.mkdir(parents=True)
        image = self.images/'stage_1.png'
        Image.new('RGB',(1920,1080),'#77bbaa').save(image)
        base = dict(seq=1,frame=41,map_id=14,pose=[1.,1.,0.])
        band = dict(origin=[0.,0.],normal=[1.,0.],half_width_m=.7)
        points = [dict(id=2,xy=[1.2,1.],margin_m=.50,clearance_m=.40)]
        self.q = dict(base,event='request',sim_time=1.,band=band,candidates=points,
                      image=f'../../navigation/{self.images.name}/stage_1.png',
                      image_sha256=sha256(image.read_bytes()).hexdigest(),request=dict(prompt='选择站位'))
        body = dict(point_id=2,yaw_deg=90.,reason='带外视野开阔')
        self.r = dict(base,event='reply',sim_time=1.5,wall_s=1.37,transport='sse',chunks=12,
                      response=dict(text=json.dumps(body,ensure_ascii=False)),**body)
        self.log = self.folder/'staging.jsonl'
        self.write(self.q,self.r)

    def write(self,*items):
        self.log.write_text(''.join(json.dumps(r)+'\n' for r in items))

    def test_inputs_bound_to_local_image_and_candidate(self):
        q,r=staging_events(self.folder)
        self.assertEqual(q['_image'].parent,self.images)
        self.assertEqual(r['_point'],q['candidates'][0])
        self.assertNotIn('_point',q)
        for q,r in [(dict(self.q,image_sha256='bad'),self.r),
                    (dict(self.q,image=str(self.images/'stage_1.png')),self.r),
                    (self.q,dict(self.r,point_id=3)),(self.q,dict(self.r,sim_time=.9)),
                    (self.q,dict(self.r,seq=2))]:
            with self.assertRaises(ValueError):
                self.write(q,r)
                staging_events(self.folder)
        self.write(self.q,dict(self.r,event='error'))
        self.assertEqual(staging_events(self.folder),[])
        self.log.unlink()
        self.assertEqual(staging_events(self.folder),[])

    def test_rotated_view_scaled_normal_and_clipping(self):
        q,r = staging_events(self.folder)
        live = online.MissionMap()
        live.center,live.scale = (0.,0.),50.
        view = online.View((592,574),live.center,live.scale)
        self.assertEqual({v for u,v in band_polygon(view,q['band'])},{252,322})
        live.center,live.scale = (2.,1.),80.
        view = online.View((592,574),live.center,live.scale)
        band=dict(normal=[0.,2.],origin=[0.,1.],half_width_m=.7)
        self.assertEqual({u for u,v in band_polygon(view,band)},{268,324})
        empty=Image.new('RGB',(1920,1200),'white')
        before=empty.copy()
        after=empty.copy()
        staging_map(before,live,q,None)
        staging_map(after,live,q,r)
        self.assertIsNotNone(ImageChops.difference(before,after).getbbox())
        # At +90 degrees the marker points toward the left of the map.
        u,v=view.point(r['_point']['xy'])
        self.assertNotEqual(before.getpixel((676+u-40,152+v)),after.getpixel((676+u-40,152+v)))
        staging_panel(after,q,r)
        for area in [(20,100,658,1050),(1286,499,1895,1060),(678,727,1260,1060)]:
            self.assertIsNone(ImageChops.difference(empty,after).crop(area).getbbox())
        self.assertEqual(after.getpixel((1322,232)),(119,187,170))

    def test_timeline_hides_choice_until_reply_and_releases_next_observation(self):
        q,r = staging_events(self.folder)
        timeline = IncrementalTimeline.__new__(IncrementalTimeline)
        timeline.stage_count=0
        timeline.stage_request=timeline.stage_answer=None
        timeline.times=[.8,1.9]
        timeline.mark=Mock()
        f=dict(step=2,sim_time=.5)
        self.assertFalse(timeline.staging_active(f))
        timeline.observe(dict(q,_staging=True))
        self.assertEqual(timeline.stage_count,1)
        self.assertIsNone(timeline.stage_answer)
        self.assertTrue(timeline.staging_active(dict(f,sim_time=1.2)))
        timeline.observe(dict(r,_staging=True))
        self.assertEqual(timeline.stage_answer['point_id'],2)
        self.assertTrue(timeline.staging_active(dict(f,sim_time=1.8)))
        self.assertFalse(timeline.staging_active(dict(f,sim_time=1.9)))
        self.assertFalse(timeline.staging_active(dict(f,step=3,sim_time=1.8)))
        self.assertEqual(timeline.mark.call_count,2)

    def test_page_includes_bound_selection_and_time_links(self):
        g=IncrementalGallery.__new__(IncrementalGallery)
        g.staging=staging_events(self.folder)
        g.stops=[g.staging[0]]
        g.fps,g.stamps=12,[i/12 for i in range(36)]
        g.reports={}
        content=g.staging_section()
        for value in ('选择 P2','+90.0°','带外视野开阔','0.50 m','stage_1.png','可以穿越',
                      'SSE 12 段','原始返回 JSON','data-frame="12"','data-frame="18"'):
            self.assertIn(value,content)
        g.stops=[]
        self.assertEqual(g.staging_section(),'')

    def test_paused_inference_counts_once_and_does_not_replace_ppo(self):
        self.write(self.q,dict(self.r,sim_time=1.))
        for name in ('events','paths','evaluation'):
            (self.folder/(name+'.jsonl')).write_text('')
        (self.folder/'vision.jsonl').write_text(json.dumps(dict(sim_time=1.8,step=2,stage='initial'))+'\n')
        info = dict(tag=self.folder.name,scene='revisit',fps=12.,forklift=dict(events=[]),
                    args=dict(incremental=True,close_stop=True,shuttle=False))
        base = dict(phase='search',step=2,map_pose=[0.,0.,0.],control_id=1)
        frames = [dict(base,sim_time=t) for t in (.5,1.,1.8)]
        timeline = IncrementalTimeline(self.folder,info,frames)
        canvas = Image.new('RGB',(1920,1080),'white')
        panels = []
        for f in frames:
            frame = timeline.overlay(canvas,f)
            panels.append(frame.getpixel((1322,232)))
            self.assertIsNone(ImageChops.difference(canvas,frame.crop((0,0,1920,1080))).crop((1290,500,1895,1060)).getbbox())
        self.assertEqual(timeline.stage_count,1)
        self.assertEqual(panels,[(255,255,255),(119,187,170),(255,255,255)])


if __name__ == '__main__':
    unittest.main()
