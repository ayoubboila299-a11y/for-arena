import io
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import ai


def png(im):
    out = io.BytesIO(); im.save(out, format='PNG'); return out.getvalue()


class PipelineTests(unittest.TestCase):
    def setUp(self):
        a = np.zeros((32, 64, 4), dtype=np.uint8)
        a[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :] * 3
        a[:, :, 1] = np.arange(32, dtype=np.uint8)[:, None] * 4
        a[:, :, 2] = 75
        a[:, :, 3] = 112
        self.original = png(Image.fromarray(a, 'RGBA'))
        self.prepared, self.size = ai._prepare(self.original)

    def test_padding_and_exact_dimensions(self):
        self.assertEqual(self.size, (64, 32))
        self.assertEqual(Image.open(io.BytesIO(self.prepared)).size, (1024, 1024))
        result = ai._finish_image(self.prepared, self.original, self.size)
        image = Image.open(io.BytesIO(result))
        self.assertEqual(image.size, (64, 32))
        self.assertEqual(image.getchannel('A').getextrema(), (112, 112))

    def test_mask_preserves_protected_pixels_exactly(self):
        m = Image.new('L', self.size, 0)
        for x in range(32, 64):
            for y in range(32): m.putpixel((x, y), 255)
        generated = Image.new('RGB', (1024,1024), (255, 10, 20))
        output = ai._finish_image(png(generated), self.original, self.size, png(m))
        result = np.asarray(Image.open(io.BytesIO(output)))
        original = np.asarray(Image.open(io.BytesIO(self.original)))
        np.testing.assert_array_equal(result[:, :32], original[:, :32])
        self.assertTrue(np.all(result[:, 32:, :3] == [255,10,20]))
        self.assertTrue(np.all(result[:, :, 3] == 112))

    def test_bad_mask_fails_before_providers(self):
        with self.assertRaises(ValueError):
            ai.generate_all_models('x', self.original, mask_bytes=png(Image.new('L',(1,1),255)))
        with self.assertRaises(ValueError):
            ai.generate_all_models('x', self.original, mask_bytes=png(Image.new('L',self.size,0)))

    def test_reject_invalid_and_non_square_result(self):
        for data in (b'not image', png(Image.new('RGB',(8,4)))):
            with self.assertRaises(ValueError): ai._reject_redraw(data, self.prepared)
        self.assertEqual(ai.similarity_score(b'broken', self.prepared), 0)

    def test_original_prompt_kept_when_rewriter_succeeds(self):
        with patch.object(ai, '_enhance_spec', return_value=('black clothes', True, '')):
            full, success, _ = ai._build_prompt('no trouser logo; change face')
        self.assertTrue(success)
        self.assertIn('no trouser logo; change face', full)
        self.assertNotIn('PRESERVE THE ORIGINAL FACE', full)

    def test_reference_is_not_silently_dropped(self):
        with patch.object(ai.config, 'get_pollinations_keys', return_value=[]), \
             patch.object(ai.config, 'CLOUDFLARE_API_TOKEN', ''), \
             patch.object(ai.config, 'LEONARDO_API_KEY', ''), \
             patch.object(ai.config, 'TOGETHER_API_KEY', ''), \
             patch.object(ai.config, 'WAVESPEED_API_KEY', ''), \
             patch.object(ai.config, 'get_hf_spaces', return_value=['dummy']), \
             patch.object(ai, '_build_prompt', return_value=('p', False, 'offline')), \
             patch.object(ai, '_generate_hf') as hf:
            results, _, _ = ai.generate_all_models('x', self.original, self.original)
            self.assertEqual(len(results), 1)
            self.assertIsNone(results[0][1])
            self.assertIn("المرجع", results[0][2])
            hf.assert_not_called()

    def test_public_upload_is_opt_in(self):
        with patch.object(ai.config, 'ALLOW_PUBLIC_IMAGE_UPLOAD', False):
            with self.assertRaises(RuntimeError): ai._upload_bridge(self.original)

    def test_masked_pipeline_with_mock_provider(self):
        mask = Image.new('L', self.size, 0)
        for x in range(32,64):
            for y in range(32): mask.putpixel((x,y),255)
        with patch.object(ai.config, 'get_pollinations_keys', return_value=['test']), \
             patch.object(ai.config, 'CLOUDFLARE_API_TOKEN', ''), \
             patch.object(ai.config, 'LEONARDO_API_KEY', ''), \
             patch.object(ai.config, 'TOGETHER_API_KEY', ''), \
             patch.object(ai.config, 'WAVESPEED_API_KEY', ''), \
             patch.object(ai.config, 'get_hf_spaces', return_value=[]), \
             patch.object(ai, '_build_prompt', return_value=('p', False, '')), \
             patch.object(ai, '_generate_pollinations', return_value=(self.prepared, 'test')):
            results, _, _ = ai.generate_all_models('x', self.original, mask_bytes=png(mask))
        self.assertEqual(len(results), 1)
        self.assertIsNotNone(results[0][1], results[0][2])
        source = np.asarray(Image.open(io.BytesIO(self.original)))
        output = np.asarray(Image.open(io.BytesIO(results[0][1])))
        np.testing.assert_array_equal(source[:, :32], output[:, :32])

if __name__ == '__main__': unittest.main()
