"""Streaming protocol, heading, and local replanning regressions."""
import io
import json
import math
import time
import unittest

import numpy as np

from navigation.observed_grid import ObservedGrid
from navigation.panorama_points import points
from navigation.panorama_drive import describe,delta_yaw
from vlm.chat import ChatError
from vlm.panorama import read_stream


def chunk(delta,finish=None):
    return b'data: '+json.dumps(dict(choices=[dict(index=0,delta=delta,finish_reason=finish)])).encode()+b'\n\n'


def read(raw):
    return read_stream(io.BytesIO(raw),'test',time.monotonic(),3.)


class StreamTest(unittest.TestCase):
    def test_deltas(self):
        response = read(b': keepalive\n'+chunk(dict(role='assistant',reasoning_content='internal'))+
            chunk(dict(content='{"point_id":'))+chunk(dict(content='1}'))+chunk({},'stop')+
            b'data: [DONE]\n')
        self.assertEqual(response['text'],'{"point_id":1}')
        self.assertEqual(response['chunks'],2)
        self.assertEqual(response['transport'],'sse')
        self.assertNotIn('internal',str(response))
        self.assertEqual(sum(response['chunk_chars']),len(response['text']))

    def test_fail_closed(self):
        done=b'data: [DONE]\n'
        for data in [chunk(dict(content='{}'))+done,chunk(dict(content='{}'),'length')+done,
                     chunk(dict(content='{}'),'stop'),chunk(dict(content='{}',tool_calls=['bad']),'stop')+done,
                     chunk(dict(content='{"a":1,"a":2}'),'stop')+done,
                     chunk(dict(content='{}'),'stop')+chunk(dict(content='{}'))+done]:
            with self.subTest(n=len(data)),self.assertRaises(ChatError):
                read(data)

    def test_descriptions(self):
        data=dict(carts=1,forklifts=0,summary='左侧蓝车')
        self.assertEqual(describe(json.dumps(data)),data)
        for bad in [dict(data,carts=True),dict(data,forklifts=-1),dict(data,summary=''),{},None]:
            with self.assertRaises(ValueError):
                describe(json.dumps(bad))

    def test_wrap_around(self):
        self.assertAlmostEqual(math.degrees(delta_yaw(math.radians(-179),math.radians(179))),2.)
        angles=[math.remainder(x,math.tau) for x in np.linspace(2.,2.+math.tau,501)]
        self.assertAlmostEqual(sum(delta_yaw(b,a) for a,b in zip(angles,angles[1:])),math.tau)

    def test_short_clear_proposals_only(self):
        cells=np.zeros((238,238),np.int8)
        cells[60:178,132:135]=100
        g=ObservedGrid(cells,dict(height=238,width=238,map_id=1,resolution=.05,origin=[-6.,-6.,0.]))
        p=points(g,[0.,0.,0.],horizon=4.3)
        self.assertGreaterEqual(len(p),6)
        self.assertTrue(all(.9<=v['distance_m']<=4.3 and
            g.path_gap([[0.,0.],v['xy']])>.04 and v['xy'][0]<.65 for v in p))
