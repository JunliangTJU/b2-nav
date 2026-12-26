"""Check the read-only path mapping used by restored navigation recordings."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.demo.check_panorama import image


class ArchivedPanoramaTests(unittest.TestCase):
    def test_recorded_root_only_used_for_comparison(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root/'outputs/runs/slam/test_run'
            folder.mkdir(parents=True)
            rel = 'outputs/runs/navigation/test_run_semantic/frame.png'
            local = root/rel
            local.parent.mkdir(parents=True)
            rgb = np.full((10, 14, 3), [20, 30, 50], dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(local), rgb[:, :, ::-1]))
            data = dict(image=os.path.relpath(local,folder), image_sha256=sha256(local.read_bytes()).hexdigest(),
                        request=dict(image_path='/recording/'+rel))
            with patch.dict(os.environ, VLN_RECORDED_PROJECT_ROOT='/recording'):
                self.assertTrue(np.array_equal(image(folder, data), rgb))
                with self.assertRaises(ValueError):
                    image(folder, dict(data, request=dict(image_path='/recording/'+rel.replace('test_run','other'))))
                with self.assertRaises(ValueError):
                    image(folder, dict(data, image_sha256='0'*64))
                local.rename(local.with_name('alternate.png'))
                local.symlink_to('alternate.png')
                with self.assertRaises(ValueError):
                    image(folder, data)
