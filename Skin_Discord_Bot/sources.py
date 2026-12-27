"""
Fetch skin .dff/.txd files and the ID -> model map from GitHub.

Built-in sources:
  * kewka/sa-skins          public/skins/{model}.dff + .txd  (geometry + texture)
                            data/samp.json                    (ID map, 0..311)
  * ayoubboila299-a11y/for-arena  "remasted skins for FP Bot"/{model}.txd
                            (remastered textures; geometry still from kewka)

A custom repository can be given as "owner/repo" (branch main). The bot tries
the layouts: public/skins/{model}.dff, skins/{model}.dff, {model}.dff.

Fetches go through api.github.com (raw Accept header) with an optional
GITHUB_TOKEN to raise rate limits. Everything is cached in memory.
"""
import json
import os
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def _headers():
    h = {'Accept': 'application/vnd.github.raw',
         'User-Agent': 'SkinDiscordBot/1.0'}
    tok = os.environ.get('GITHUB_TOKEN')
    if tok:
        h['Authorization'] = f'Bearer {tok}'
    return h


def _fetch(url, timeout=120):
    if url in _cache:
        return _cache[url]
    req = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    _cache[url] = data
    return data


def _api_url(owner_repo, path, branch=None):
    p = '/'.join(urllib.parse.quote(seg) for seg in path.split('/'))
    u = f'https://api.github.com/repos/{owner_repo}/contents/{p}'
    if branch:
        u += f'?ref={urllib.parse.quote(branch)}'
    return u


def _raw_url(owner_repo, branch, path):
    p = '/'.join(urllib.parse.quote(seg) for seg in path.split('/'))
    return f'https://raw.githubusercontent.com/{owner_repo}/{branch}/{p}'


def fetch_file(owner_repo, path, branch='main'):
    """Fetch one file from a GitHub repo (api raw first, raw CDN fallback)."""
    try:
        return _fetch(_api_url(owner_repo, path, branch))
    except Exception:
        return _fetch(_raw_url(owner_repo, branch, path))


def get_idmap():
    """ID (int) -> model name, live from kewka/sa-skins with embedded fallback."""
    # live first (keeps up to date), embedded copy if offline / rate-limited
    try:
        data = fetch_file('kewka/sa-skins', 'data/samp.json')
        entries = json.loads(data)
        m = {int(e['id']): e['model'] for e in entries if 'id' in e and 'model' in e}
        if m:
            return m
    except Exception:
        pass
    with open(os.path.join(HERE, 'idmap.json'), 'r', encoding='utf-8') as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def _try_layouts(owner_repo, model, ext, branch='main'):
    errs = []
    for path in (f'public/skins/{model}.{ext}', f'skins/{model}.{ext}', f'{model}.{ext}'):
        try:
            return fetch_file(owner_repo, path, branch)
        except Exception as e:
            errs.append(f'{path}: {e}')
    raise FileNotFoundError(f'{model}.{ext} not found in {owner_repo} '
                            f'-> ' + ' | '.join(errs[:2]))


def get_skin_files(model, source='kewka'):
    """Return (dff_bytes, txd_bytes, source_used) for a model name.

    source:
      'kewka'  -> geometry + texture from kewka/sa-skins
      'fpbot'  -> geometry from kewka, texture from the FP Bot folder if present
      'owner/repo' -> custom repository (layouts tried automatically)
    """
    model = model.lower().strip()
    if source == 'fpbot':
        dff = _try_layouts('kewka/sa-skins', model, 'dff')
        try:
            txd = fetch_file('ayoubboila299-a11y/for-arena',
                             f'remasted skins for FP Bot/{model}.txd', 'main')
            return dff, txd, 'fpbot-txd + kewka-dff'
        except Exception:
            txd = _try_layouts('kewka/sa-skins', model, 'txd')
            return dff, txd, 'kewka (fpbot txd not found)'
    if source and '/' in source and source != 'kewka':
        dff = _try_layouts(source, model, 'dff')
        try:
            txd = _try_layouts(source, model, 'txd')
        except Exception:
            txd = _try_layouts('kewka/sa-skins', model, 'txd')
        return dff, txd, source
    # default kewka
    dff = _try_layouts('kewka/sa-skins', model, 'dff')
    txd = _try_layouts('kewka/sa-skins', model, 'txd')
    return dff, txd, 'kewka/sa-skins'
