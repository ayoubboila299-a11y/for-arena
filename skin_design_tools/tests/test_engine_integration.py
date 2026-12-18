"""Optional offline integration test; provide paired assets through environment variables."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'discord_skin_bot' / 'vendor'))
sys.path.insert(0, str(ROOT / 'skin_design_tools' / 'user_supplied'))


@unittest.skipUnless(os.environ.get('SKIN_TEST_DFF') and os.environ.get('SKIN_TEST_TXD'),
                     'Set SKIN_TEST_DFF and SKIN_TEST_TXD to run the real-asset smoke test')
class EngineIntegration(unittest.TestCase):
    def test_read_bind_and_render_multiple_angles(self):
        import numpy as np
        import engine
        import appearance, atelier_core, previewer_core  # ensure dependent modules import
        mesh = engine.read_model(os.environ['SKIN_TEST_DFF'])
        textures = engine.read_dictionary(os.environ['SKIN_TEST_TXD'])
        index, materials = engine.bind_materials(mesh, textures)
        self.assertGreater(len(mesh['v']), 0)
        self.assertGreater(len(mesh['tri']), 0)
        self.assertTrue(np.isfinite(mesh['uv']).all())
        for angle in (0, 90, 180, 270):
            image, face_ids, _ = engine.render(mesh, textures[index]['image'], 256, angle, materials, alpha_test=True)
            self.assertEqual(image.size, (256, 256))
            self.assertTrue((face_ids >= 0).any(), f'No triangles rendered at {angle} degrees')

if __name__ == '__main__': unittest.main()
