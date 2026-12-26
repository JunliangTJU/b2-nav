"""Check the cold-start shell entrypoint through postprocessing without a GPU or network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import unittest


class PanoramaEntryTest(unittest.TestCase):
    def test_launch_and_request(self):
        root=Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            scripts=work/'scripts/demo'
            scripts.mkdir(parents=True)
            py=work/'.venv-isaaclab/bin/python'
            py.parent.mkdir(parents=True)
            py.write_text('''#!/bin/bash
set -eu
echo "$*" >> stages
if [[ "$2" == scripts/demo/with_vlm_gateway.py ]]; then
    [[ "$9" == "$3" && "$8" == u5 ]]
    dir="outputs/runs/slam/$3"
    mkdir -p "$dir"
    for file in controls.jsonl panorama.jsonl raw.mp4; do echo x > "$dir/$file"; done
elif [[ "$2" == scripts/demo/render_panorama.py ]]; then
    echo x > "outputs/videos/${3}_decode.json"
fi
''')
            py.chmod(0o700)
            for f in ('run_panorama.sh','build_panorama.sh'):
                shutil.copyfile(root/'scripts/demo'/f,scripts/f)
            env={'PATH':os.environ['PATH'],'HOME':tmp}
            run=subprocess.run(['bash',str(scripts/'run_panorama.sh')],cwd=work,
                    env=env,capture_output=True,text=True,timeout=8)
            stages=(work/'stages').read_text().splitlines()
            self.assertEqual(run.returncode,0,run.stderr+str(stages))
            self.assertEqual([s.split()[1].split('/')[-1] for s in stages],[
                'with_vlm_gateway.py','replay_policy.py','check_online_mission.py',
                'check_panorama.py','render_panorama.py','panorama_gallery.py'])
            tag=stages[0].split()[2]
            self.assertRegex(tag,r'^pano_revisit_\d{8}_\d{6}_\d{6}$')
            self.assertTrue(all(tag in s for s in stages))
            self.assertIn('--scene revisit --samples 4 --budget 65 --panorama',stages[0])
