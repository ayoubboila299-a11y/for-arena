"""Isolated regression tests: don't mix the original and high-quality modules."""
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HQ = ROOT / 'skin_design_tools' / 'high_quality'
VENDOR = ROOT / 'discord_skin_bot' / 'vendor'

class HighQualityTests(unittest.TestCase):
    def run_hq(self, code):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join((str(HQ), str(VENDOR)))
        env.pop('ATELIER_RENDER_SIZE', None)
        p = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=ROOT, env=env,
                           text=True, capture_output=True, timeout=90)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_no_cpu_governor_or_source_downsize(self):
        self.run_hq('''
            import types
            from unittest.mock import patch
            import engine
            from PIL import Image
            assert engine._DEFAULT_RENDER_SIZE == 1024
            class Detector:
                def detect(self, image):
                    assert image.numpy_view().shape[:2] == (1000, 1600)
                    point = types.SimpleNamespace(x=0.5, y=0.5)
                    return types.SimpleNamespace(face_landmarks=[[point]*468])
            engine._DETECTOR=Detector()
            with patch('time.sleep', side_effect=AssertionError('CPU throttling')):
                engine.cpu_pace(0.2)
                assert engine.landmarks(Image.new('RGB', (1600,1000))).shape == (468,2)
        ''')

    def test_2048_txd_pixel_roundtrip(self):
        self.run_hq('''
            import tempfile
            from pathlib import Path
            import numpy as np
            from PIL import Image
            import engine
            src=Path('WT_Interior_Commander_ID280_OriginalFace')
            texture=Image.open(src/'lapd1_WT_OriginalFace_2048.png').convert('RGBA')
            result=engine.patch_txd((src/'lapd1_WT_Commander.txd').read_bytes(),texture)
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp)/'result.txd'
                out.write_bytes(result)
                decoded=engine.read_dictionary(out)[0]['image']
                assert decoded.size == (2048,2048)
                assert np.array_equal(np.asarray(decoded),np.asarray(texture))
        ''')

    def test_face_mode_preserves_texture_and_source_dimensions(self):
        self.run_hq('''
            import tempfile
            from pathlib import Path
            from unittest.mock import patch
            import numpy as np
            from PIL import Image
            import atelier_core as a
            import engine
            src=Path("WT_Interior_Commander_ID280_OriginalFace/lapd1_WT_Commander.txd")
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp)
                dff=root/"stub.dff"; dff.write_bytes(b"stub")
                face=root/"face.png"; Image.new("RGB",(1600,1000)).save(face)
                seen={}
                def fake_auto(mesh, texture, source, *args, **kwargs):
                    seen["texture"]=texture.size;seen["source"]=source.size
                    return texture, None, None, {}, np.zeros((texture.height,texture.width))
                def fake_mesh(*args, **kwargs): return {"material_texture": [0]}
                def fake_render(*args, **kwargs): return (Image.new("RGBA",(64,64)),None,None)
                with patch.object(a,"read_model",fake_mesh), patch.object(a,"bind_materials",lambda mesh,tex:(0,[tex[0]["image"]])), patch.object(a,"orient_mesh_for_face"), patch.object(a,"automatic",fake_auto), patch.object(a,"unify_from_reference",side_effect=AssertionError("face mode invoked unification")), patch.object(a,"patch_many",lambda original,repl:original), patch.object(a,"render",fake_render), patch.object(a,"landmarks",lambda source:None), patch.object(a.quality,"face_metrics",return_value={}), patch.object(a.quality,"face_warnings",return_value=[]):
                    result=a.build_atelier_package_from_files(dff,src,face,280,"face",root,"lapd1")
                assert seen == {"texture":(1024,1024),"source":(1600,1000)}, seen
                assert Image.open(result[2]).size==(1024,1024)
                assert result[6]["watermarkPayload"] is None
        ''')

    def test_stage_and_unrestricted_asset_fetch_setup(self):
        self.run_hq('''
            import previewer_core, skin_repository
            from PIL import Image
            import tempfile
            from pathlib import Path
            assert skin_repository.MAX_ASSET_BYTES == 0
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'texture.png'
                Image.new('RGBA',(1800,1000),(1,2,3,255)).save(p)
                assert previewer_core.prepare_uploaded_texture(p,1024,1024).size == (1800,1024)
        ''')

if __name__ == '__main__': unittest.main()
