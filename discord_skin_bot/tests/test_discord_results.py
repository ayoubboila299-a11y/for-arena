import unittest
from unittest.mock import AsyncMock, patch
import bot


class ResultTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_message_owns_its_candidate_and_mask(self):
        interaction = unittest.mock.MagicMock()
        interaction.channel_id = 42
        interaction.user.id = 10
        messages = [unittest.mock.MagicMock(id=1001), unittest.mock.MagicMock(id=1002)]
        interaction.followup.send = AsyncMock(side_effect=messages)
        mask = b'mask'
        results = [('one', b'first', ''), ('two', b'second', '')]
        bot.bot.edit_cache.clear()
        with patch.object(bot, 'log_event', AsyncMock()):
            await bot._send_multi_results(interaction, 'prompt', b'base', None, results, True, '', mask)
        self.assertEqual(interaction.followup.send.await_count, 2)
        self.assertEqual(bot.bot.edit_cache[1001]['result'], b'first')
        self.assertEqual(bot.bot.edit_cache[1002]['result'], b'second')
        self.assertEqual(bot.bot.edit_cache[1002]['mask'], mask)
        bot.bot.edit_cache.clear()

if __name__ == '__main__': unittest.main()
