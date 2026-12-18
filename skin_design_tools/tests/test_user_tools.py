"""Offline smoke tests for the independent pieces of the supplied files.

No network, Discord, landmarks model or unsupported `engine.py` is simulated.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'user_supplied'))
import quality
import skin_repository as repository


class QualitySmokeTests(unittest.TestCase):
    def metrics_fixture(self):
        points=np.full((468,2),128,dtype=np.float32)
        for i,idx in enumerate(quality._OVAL):
            angle=np.pi*2*i/len(quality._OVAL)
            points[idx]=[128+95*np.cos(angle),128+110*np.sin(angle)]
        points[quality._CHEEK_L]=[33,128];points[quality._CHEEK_R]=[223,128]
        points[quality._NOSE]=[128,130]
        for idx in quality._EYE_R:points[idx]=[88,100]
        for idx in quality._EYE_L:points[idx]=[168,100]
        return points

    def test_metrics_and_advisory_warnings(self):
        image=Image.new('RGB',(256,256),(110,110,110))
        result=quality.face_metrics(image,self.metrics_fixture())
        self.assertEqual(result['face_w'],190)
        self.assertAlmostEqual(result['yaw'],0,places=5)
        self.assertEqual(result['luma'],110)
        self.assertTrue(any('ضبابية' in w for w in quality.face_warnings(result)))

    def test_warning_thresholds(self):
        values=dict(face_w=100,yaw=.3,roll=15,sharpness=4,luma=40,side_diff=.4,cropped_pts=12)
        warnings=quality.face_warnings(values)
        for word in ('مقصوصة','صغير','أمامي','مائل','ضبابية','مظلمة','الإضاءة'):
            self.assertTrue(any(word in w for w in warnings),word)
        self.assertFalse(quality.output_warnings({'ratio':.01,'pixels':100}))
        self.assertTrue(quality.output_warnings({'ratio':.2,'pixels':1000}))

    def test_residual_failure_is_not_proof_of_quality(self):
        # Document the upstream fail-open return: callers must not equate zero
        # with verified success if a callback failed.
        result=quality.skin_residual(None,[],0,{},None,None,None,None,None)
        self.assertEqual(result,{'ratio':0.0,'pixels':0})


class FakeContent:
    def __init__(self, data): self.data=data
    async def iter_chunked(self, _size):
        yield self.data


class FakeResponse:
    def __init__(self,data,status=200):
        self.status=status;self.content_length=len(data);self.content=FakeContent(data)
    async def __aenter__(self):return self
    async def __aexit__(self,*_args):return False


class FakeSession:
    def __init__(self,data): self.data=data
    def get(self,*_args,**_kwargs):return FakeResponse(self.data)


class RepositorySmokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_download_validate_and_atomic_file(self):
        data=(0x10).to_bytes(4,'little')+b'12345678'
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.dff'
            await repository._download_asset(FakeSession(data),'mock://never-used',path,0x10)
            self.assertEqual(path.read_bytes(),data)
            self.assertFalse((Path(temp)/'model.dff.part').exists())

    async def test_bad_data_does_not_replace_existing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.dff';path.write_bytes(b'existing')
            with self.assertRaises(repository.SkinRepositoryError):
                await repository._download_asset(FakeSession(b'invalid data'),'mock://never-used',path,0x10)
            self.assertEqual(path.read_bytes(),b'existing')
            self.assertFalse((Path(temp)/'model.dff.part').exists())

    async def test_out_of_range_rejected_before_network(self):
        with patch.object(repository,'get_skin_catalog') as catalog:
            with self.assertRaises(repository.SkinRepositoryError):
                await repository.download_skin_assets(313,'not-used')
            catalog.assert_not_called()

if __name__ == '__main__': unittest.main()
