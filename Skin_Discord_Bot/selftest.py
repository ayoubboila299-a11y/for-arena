"""
Offline end-to-end test of the whole pipeline (no Discord, no AI keys).
Fetches a skin from GitHub, runs the engine with the Mock AI backend,
and writes the TXD + previews to ./bot_out/.

Usage:  python selftest.py [skin_id]     (default 173)
"""
import os
import sys

import ai_backends
import skinengine
import sources

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'bot_out')


def main():
    skin_id = int(sys.argv[1]) if len(sys.argv) > 1 else 173
    idmap = sources.get_idmap()
    model = idmap[skin_id]
    print(f'ID {skin_id} -> model {model}')
    dff, txd, used = sources.get_skin_files(model, 'kewka')
    print(f'fetched dff={len(dff)}B txd={len(txd)}B from {used}')
    tpl = open(os.path.join(HERE, 'template144.bin'), 'rb').read()[:144]
    res = skinengine.build_skin(
        dff, txd, ai_backends.MockBackend(),
        user_prompt='black balaclava, brown bowler hat, black turtleneck, '
                    'brown leather harness, belt, black cargo pants',
        template144=tpl, model_name=model)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, f'{model}.txd'), 'wb').write(res['txd'])
    open(os.path.join(OUT, f'{model}_1024.txd'), 'wb').write(res['txd_1024'])
    res['design'].save(os.path.join(OUT, f'{model}_design_2048.png'))
    res['preview_sheet'].save(os.path.join(OUT, f'{model}_preview_sheet.png'))
    open(os.path.join(OUT, f'{model}_preview.gif'), 'wb').write(res['preview_gif'])
    print('mode:', res['mode'], '| edits:', res['edits_ok'], '/', res['edits_tot'])
    print('parts:', res['parts'])
    print('txd sizes:', len(res['txd']), len(res['txd_1024']),
          '| design:', res['design'].size, '| gif:', len(res['preview_gif']), 'bytes')
    print('OUT ->', OUT)


if __name__ == '__main__':
    main()
