"""Synthetic second-station stream tests, no simulator or video encoder required."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageChops

from scripts.demo.incremental_gallery import IncrementalGallery
from scripts.demo.render_incremental import (
    BinSweep, IncrementalTimeline, bin_box, bin_mark, bin_panel, requests,
)


class BinSweepPresentationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/'slam'/'inc_oneway_20261223_121200_111111'
        self.folder.mkdir(parents=True)
        self.log = self.folder/'bin_sweep.jsonl'
        self.info = dict(scene='revisit',tag=self.folder.name,frames=60,ok=True,
                         args=dict(incremental=True,close_stop=True,shuttle=False),
                         fps=12.,forklift=dict(events=[]),instruction='单箱')
        for name in ('paths','events','evaluation'):
            (self.folder/(name+'.jsonl')).write_text('')
        (self.folder/'vision.jsonl').write_text(json.dumps(dict(step=2,sim_time=.5,stage='initial'))+'\n')
        self.base = dict(sweep=1,stage_seq=2,map_id=4,pose=[.1,.4,.8])
        self.start = self.event('start',1.,0.,turn_sign=-1)
        self.stamp = dict(seq=1,id=1,frame=100,capture_s=1.25)
        self.q = self.event('request',1.25,25.,**self.stamp,yaw_deg=30.,request=dict(prompt='本局单箱'),
                            image='board.png',image_sha256=self.image('board.png',(1920,1080),'#aabbcc'),
                            raw_image='raw.png',raw_sha256=self.image('raw.png',(640,480),'#ababab'))
        reply = dict(action='target',bbox=[200,300,600,800],summary='地面单箱线索',reason='紫色')
        self.r = self.event('reply',1.5,36.,**self.stamp,**reply,box_space='ray',yaw_deg=-36.,
                            response=dict(text=json.dumps(reply)),wall_s=1.6,transport='sse',chunks=9)
        self.commit = self.event('commit',1.5,36.,seq=1,yaw_deg=-36.,reason='紫色')
        self.settled = self.event('settled',1.75,38.,seq=1,yaw_deg=-36.)
        self.end = self.event('locked',2.75,40.)
        self.write(self.start,self.q,self.r,self.commit,self.settled,self.end)

    def image(self,name,size,color):
        p = self.folder/name
        Image.new('RGB',size,color).save(p)
        return sha256(p.read_bytes()).hexdigest()

    def event(self,kind,t,progress,**kw):
        return dict(self.base,event=kind,sim_time=t,progress_deg=progress,**kw)

    def write(self,*stream):
        self.log.write_text(''.join(json.dumps(r)+'\n' for r in stream))

    def test_recorded_images_and_matching_result_only(self):
        events = requests(self.folder,bins=True)
        self.assertEqual(events[1]['_image'],self.folder/'board.png')
        for q,r in ((dict(self.q,raw_sha256='bad'),self.r),(self.q,dict(self.r,frame=200)),
                    (self.q,dict(self.r,stage_seq=99)),(self.q,dict(self.r,action='move'))):
            self.write(self.start,q,r)
            with self.assertRaises(ValueError):
                requests(self.folder,bins=True)
        self.log.write_text('')
        self.assertEqual(requests(self.folder,bins=True),[])
        self.log.unlink()
        self.assertEqual(requests(self.folder,bins=True),[])

    def test_box_coordinate_space_and_early_turn(self):
        self.assertEqual(bin_box(self.r),(.2,.3,.6,.8))
        whole = [(992+896*.2)/1.92,(63+672*.3)/1.08,(992+896*.6)/1.92,(63+672*.8)/1.08]
        for a,b in zip(bin_box(dict(self.r,box_space='board',bbox=whole)),bin_box(self.r)):
            self.assertAlmostEqual(a,b)
        self.assertIn('提前',bin_mark(self.commit))
        self.assertNotIn('提前',bin_mark(dict(self.commit,progress_deg=360.)))
        self.assertIn('重复',bin_mark(dict(event='rejected')))
        self.assertNotIn('锁定',bin_mark(dict(event='final_look')))

    def test_false_bearing_resume_and_full_rotation(self):
        sweep=BinSweep()
        for e in (self.start,self.q,self.r,self.commit,self.settled):
            sweep.observe(e)
        f=dict(step=2,phase='turn')
        self.assertTrue(sweep.active(f))
        self.assertEqual(sweep.progress(f),38.)
        self.assertEqual(sweep.progress(dict(f,bin_progress_deg=41.)),41.)
        self.assertFalse(sweep.active(dict(f,phase='observe')))
        sweep.observe(self.event('resume',2.2,41.))
        self.assertIsNone(sweep.commit)
        self.assertIsNone(sweep.result)
        self.assertIn('继续原地环视',sweep.detail(f))
        sweep.observe(dict(self.q,seq=2))
        sweep.observe(dict(self.r,seq=2))
        sweep.observe(self.event('rejected',2.6,59.,seq=2))
        self.assertIn(2,sweep.rejected)
        self.assertIsNone(sweep.commit)
        sweep.observe(self.event('exhausted',5.,360.))
        self.assertFalse(sweep.active(dict(f,phase='bin_wait')))
        sweep.observe(dict(self.start,sweep=2))
        self.assertEqual(sweep.count,2)
        self.assertNotIn(2,sweep.rejected)

    def test_model_target_rejected_by_measured_stack_height(self):
        original=json.loads(self.r['response']['text'])
        result=dict(self.r,action='scan',bbox=None,yaw_deg=None,proposal=original,height_m=.62,
                    box_space='now',summary='叠箱',reason='继续环视',
                    response=dict(text='```json\n'+self.r['response']['text']+'\n```'))
        self.write(self.start,self.q,result)
        events=requests(self.folder,bins=True)
        start,q,r=events
        self.assertEqual(bin_box(r),(.2,.3,.6,.8))
        self.assertEqual(bin_mark(r),'测高排除叠箱')
        sweep=BinSweep()
        for item in events:
            sweep.observe(item)
        self.assertIsNone(sweep.commit)
        # The next request may already be in flight. Draw the rejected proposal on frame 100 only.
        sweep.observe(dict(q,seq=2,frame=101))
        canvas=Image.new('RGB',(1920,1080),'white')
        with patch('scripts.demo.render_incremental.line') as lines:
            bin_panel(canvas,sweep,{})
        labels=' '.join(call.args[3] for call in lines.call_args_list)
        for value in ('拼图请求 #2','右图帧 100','VLM大脑 #1','target','紫色','RGB-D 测高 0.62 m','执行 scan'):
            self.assertIn(value,labels)
        self.assertEqual(canvas.getpixel((1706,231)),(255,154,50))
        g=IncrementalGallery.__new__(IncrementalGallery)
        g.stamps,g.fps=[i/12 for i in range(60)],12
        page=g.bin_query(q,events)
        for value in ('VLM大脑建议复看','target','地面单箱线索','紫色','RGB-D 测高 0.62 m',
                      '排除叠箱','机器人执行 scan','原始返回 JSON'):
            self.assertIn(value,page)
        self.assertNotIn('复看朝向依据',page)

    def test_video_stays_out_of_camera_ppo_and_recheck(self):
        sequence = ((.8,'search'),(1.25,'bin_sweep'),(1.5,'bin_stop'),(1.8,'turn'),
                    (2.2,'observe'),(2.8,'approach'),(3.,'verify'))
        frames = [dict(step=2,sim_time=t,phase=phase,map_pose=[.1,.4,.8],control_id=1)
                  for t,phase in sequence]
        timeline = IncrementalTimeline(self.folder,self.info,frames)
        canvas=Image.new('RGB',(1920,1080),'white')
        saved=[]
        for f in frames:
            frame = timeline.overlay(canvas,f)
            saved.append(frame)
            diff = ImageChops.difference(canvas,frame.crop((0,0,1920,1080)))
            self.assertIsNone(diff.crop((1290,500,1895,1060)).getbbox())
            self.assertIsNone(diff.crop((21,100,656,1050)).getbbox())
            if f['phase'] in ('observe','approach','verify'):
                self.assertIsNone(diff.crop((1290,150,1890,470)).getbbox())
            if f['phase']=='bin_sweep':
                self.assertIsNone(timeline.bins.result)
        self.assertEqual(saved[1].getpixel((1322,232)),(170,187,204))
        self.assertEqual(saved[1].getpixel((1706,231)),(171,171,171))
        self.assertNotEqual(saved[2].getpixel((1706,231)),(171,171,171))
        self.assertEqual(timeline.bins.count,1)

    def test_html_counts_and_links_are_separate(self):
        g = IncrementalGallery.__new__(IncrementalGallery)
        g.stamps,g.fps=[i/12 for i in range(60)],12
        g.stops,g.queries,g.sync_count=[],[],3
        g.bin_stream=requests(self.folder,bins=True)
        g.bin_count=1
        g.close,g.oneway,g.title,g.tag=False,None,'测试',self.folder.name
        g.menu=g.reports_panel=g.memory=Mock(return_value='')
        page=g.page()
        for phrase in ('共请求 4 次','第二站环视 1 次','原始相机帧 100','board.png','raw.png',
                       '提前转向复看','三帧锁定单箱','地面单箱线索','SSE 9 段',
                       'data-frame="15"','data-frame="18"','data-frame="33"'):
            self.assertIn(phrase,page)
        g.bin_stream=[]
        self.assertEqual(g.bin_section(),'')


if __name__=='__main__':
    unittest.main()
