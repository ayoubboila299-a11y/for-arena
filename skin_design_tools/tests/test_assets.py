"""Verify user-supplied model and background can be read without network."""
import unittest
import zipfile
from pathlib import Path
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / 'user_supplied'

class AssetTests(unittest.TestCase):
    def test_background_size_and_integrity(self):
        with Image.open(ASSETS / 'pro_fashion_background.png') as im:
            self.assertEqual(im.size, (2048, 1536))
            im.verify()

    def test_landmarker_bundle_integrity(self):
        with zipfile.ZipFile(ASSETS / 'face_landmarker.task') as bundle:
            self.assertIsNone(bundle.testzip())
            self.assertIn('face_detector.tflite', bundle.namelist())
            self.assertIn('face_landmarks_detector.tflite', bundle.namelist())

if __name__ == '__main__': unittest.main()
