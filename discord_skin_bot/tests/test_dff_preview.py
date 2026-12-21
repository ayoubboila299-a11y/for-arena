import io
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
from PIL import Image
import bot
import dff_preview

FIXTURE = Path(__file__).parent / 'fixtures' / 'synthetic.dff'


def image_bytes(color='red'):
    buf=io.BytesIO();Image.new('RGB',(32,32),color).save(buf,format='PNG');return buf.getvalue()


class DffTests(unittest.TestCase):
    def test_real_parser_and_renderer_with_generated_dff(self):
        info, views, uv = dff_preview.inspect_and_render(FIXTURE.read_bytes(),image_bytes())
        self.assertEqual((info['texture'],info['vertices'],info['triangles']),('example',3,1))
        self.assertEqual(info['uv_outside_vertices'],3)
        self.assertEqual(Image.open(io.BytesIO(views)).size,(1520,654))
        atlas=np.array(Image.open(io.BytesIO(uv)).convert('RGB'))
        # V is in 1..2, so green edges must be drawn into the repeated tile.
        self.assertGreater(int(((atlas[:,:,1] > 20) & (atlas[:,:,0] < 250)).sum()),100)
        self.assertTrue(np.any(np.array(Image.open(io.BytesIO(views)))[:,:,0] > 200))

    def test_corrupt_and_oversize_are_rejected(self):
        for dff in (b'', b'garbage', FIXTURE.read_bytes()[:50], b'x'*(dff_preview.MAX_DFF_BYTES+1)):
            with self.assertRaises(dff_preview.PreviewError):
                dff_preview.inspect_and_render(dff,image_bytes())

    def test_multiple_materials_are_refused(self):
        import sys
        sys.path.insert(0, str(Path(__file__).parents[1] / 'vendor'))
        from gtaLib import dff
        model = dff.dff(); model.load_memory(FIXTURE.read_bytes())
        materials = model.clumps[0].geometry_list[0].materials
        materials.append(materials[0])
        with self.assertRaisesRegex(dff_preview.PreviewError, 'خامة واحدة'):
            dff_preview.inspect_and_render(model.write_memory(0x36003), image_bytes())

    def test_invalid_texture_is_rejected(self):
        with self.assertRaises(dff_preview.PreviewError):
            dff_preview.inspect_and_render(FIXTURE.read_bytes(), b'bad texture')


class DffDiscordTests(unittest.IsolatedAsyncioTestCase):
    async def test_result_renders_each_candidate_and_keeps_dff_for_buttons(self):
        interaction=MagicMock();interaction.channel_id=42
        interaction.followup.send=AsyncMock(side_effect=[MagicMock(id=11),MagicMock(id=12)])
        model=b'dff-data';fake_image=image_bytes()
        report={'texture':'test','vertices':3,'triangles':1,'uv_outside_vertices':0,'image_width':32,'image_height':32}
        mock_render=AsyncMock(side_effect=[(report, fake_image, fake_image),(report,fake_image,fake_image)])
        bot.bot.edit_cache.clear()
        with patch.object(bot,'log_event',AsyncMock()), patch.object(bot.perf,'run_heavy',mock_render):
            await bot._send_multi_results(interaction,'p',b'base',None,[('a',b'first',''),('b',b'second','')],True,'',None,model)
        self.assertEqual(mock_render.await_count,2)
        self.assertEqual(mock_render.await_args_list[0].args[1:],(model,b'first'))
        self.assertEqual(mock_render.await_args_list[1].args[1:],(model,b'second'))
        self.assertEqual(bot.bot.edit_cache[12]['dff'],model)
        for call in interaction.followup.send.await_args_list:
            self.assertEqual(len(call.kwargs['files']),3)
        bot.bot.edit_cache.clear()

    async def test_failed_preflight_never_calls_ai(self):
        interaction=MagicMock();interaction.channel_id=42
        interaction.response.defer=AsyncMock();interaction.followup.send=AsyncMock()
        image=MagicMock(content_type='image/png',size=100);image.read=AsyncMock(return_value=image_bytes())
        model=MagicMock(filename='bad.dff',size=10);model.read=AsyncMock(return_value=b'bad')
        loader=MagicMock();loader.start=AsyncMock();loader.dismiss=AsyncMock()
        with patch.object(bot,'can_use',return_value=True),patch.object(bot.bot,'touch'),patch.object(bot,'log_event',AsyncMock()),patch.object(bot,'Loader',return_value=loader),patch.object(bot.perf,'run_heavy',AsyncMock(side_effect=dff_preview.PreviewError('bad'))),patch.object(bot.perf,'run_ai',AsyncMock()) as generate:
            await bot.edit_command.callback(interaction,'test',image,None,None,model)
            generate.assert_not_awaited()
        interaction.followup.send.assert_awaited()

if __name__=='__main__':unittest.main()
