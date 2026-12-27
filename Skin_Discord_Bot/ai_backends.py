"""
Free AI backends for the skin bot (mix of free models, tried in order).

Order (best first):
  1. Gradio Space FLUX.1-Kontext-dev - img2img editing (endpoint auto-
     discovered). Uses the HF token's ZeroGPU quota when HF_TOKEN is set;
     the daily quota can run out mid-run, hence the fallbacks below.
  2. Pollinations                - legacy keyless kontext img2img
     (image.pollinations.ai, needs a public URL for the view) and, with a
     free API key, gen.pollinations.ai/v1/images/edits.
  3. Cloudflare Workers AI       - FLUX.2-klein-4b img2img (multipart),
     SD1.5 img2img JSON.
  4. Hugging Face Inference      - SD3-medium via the router; currently
     returns 402 (Inference Providers billing) without a payment method,
     so it is only a last resort. BLIP captioning also via HF.
  The engine never splats concept images onto the UV.

Every backend exposes: edit_image(pil, prompt) -> pil, gen_image(prompt) -> pil,
and optionally caption(pil) -> str. `get_backend(env)` returns a chained
backend that tries each configured backend in order.
"""
import base64
import contextlib
import io
import os
import time
import urllib.parse

import requests
from PIL import Image


def _to_png_bytes(pil):
    buf = io.BytesIO()
    pil.convert('RGB').save(buf, format='PNG')
    return buf.getvalue()


def _from_bytes(data):
    return Image.open(io.BytesIO(data)).convert('RGB')


def _hf_error_hint(status, body):
    body = (body or '')[:300]
    if status in (401, 403):
        hint = ('HF token rejected / missing permission — create a fine-grained '
                'token with "Make calls to Inference Providers" permission.')
    elif status == 404:
        hint = ('model not served by the hf-inference provider anymore '
                '(api-inference.huggingface.co was decommissioned).')
    elif status == 410:
        hint = ('model deprecated on the hf-inference provider (410 Gone) — '
                'SDXL/FLUX were removed; use SD3-medium which is still served.')
    elif status == 402:
        hint = ('HF Inference Providers billing required (add a card for '
                '$0.10/mo credits) — without a card HF editing is unavailable; '
                'Kontext/Pollinations/Cloudflare are the free paths.')
    elif status == 503:
        hint = 'model loading, try again in a bit.'
    else:
        hint = ''
    return f'HTTP {status}: {hint} {body}'.strip()


def _model_unavailable(e):
    s = str(e)
    return 'HTTP 404' in s or 'HTTP 410' in s or 'HTTP 402' in s


def _image_from_json(data):
    """Extract an image from OpenAI-style / provider JSON responses."""
    candidates = []
    if isinstance(data, dict):
        if isinstance(data.get('data'), list):
            candidates = data['data']
        elif isinstance(data.get('images'), list):
            candidates = data['images']
        elif 'image' in data:
            candidates = [data['image']]
        else:
            candidates = [data]
    elif isinstance(data, list):
        candidates = data
    for c in candidates:
        if isinstance(c, str):
            if c.startswith('data:image'):
                return _from_bytes(base64.b64decode(c.split(',', 1)[1]))
            if c.startswith('http'):
                return _from_bytes(requests.get(c, timeout=300).content)
            try:
                return _from_bytes(base64.b64decode(c))
            except Exception:
                continue
        if isinstance(c, dict):
            if c.get('b64_json'):
                return _from_bytes(base64.b64decode(c['b64_json']))
            if c.get('url'):
                return _from_bytes(requests.get(c['url'], timeout=300).content)
            if c.get('image'):
                return _image_from_json({'image': c['image']})
    raise RuntimeError(f'no image found in JSON response: {str(data)[:200]}')


def _aligned(src, out):
    """True if `out` plausibly edits `src` in place (same grey background,
    same silhouette). Rejects txt2img-style outputs from backends that
    ignored the input image — those shred when back-projected."""
    try:
        import numpy as np
        s = np.array(src.convert('RGB').resize((256, 256)))
        o = np.array(out.convert('RGB').resize((256, 256)))

        def bg_fg(a):
            border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).reshape(-1, 3)
            med = np.median(border, axis=0)
            fg = np.abs(a.astype(int) - med).max(2) > 24
            return med, fg

        ms, fs = bg_fg(s)
        mo, fo = bg_fg(o)
        if np.abs(ms - mo).mean() > 30:
            return False
        union = int((fs | fo).sum())
        if union == 0:
            return True
        return float((fs & fo).sum()) / union >= 0.50
    except Exception:
        return True  # never block on a checker crash


class HFBackend:
    """Hugging Face Inference (router endpoint, free token).

    The legacy https://api-inference.huggingface.co host has been
    decommissioned (its DNS no longer resolves); the successor is
    https://router.huggingface.co/hf-inference/models/{model} with the
    same request/response shapes.
    """
    name = 'huggingface'

    def __init__(self, token):
        self.token = token
        self.api = 'https://router.huggingface.co/hf-inference/models'

    def _headers(self):
        return {'Authorization': f'Bearer {self.token}'}

    def _post(self, model, payload, timeout=300, want_image=True):
        last_exc = None
        for attempt in range(2):
            try:
                r = requests.post(f'{self.api}/{model}', headers=self._headers(),
                                  json=payload, timeout=timeout)
            except requests.ConnectionError as e:
                last_exc = e
                if attempt == 0:
                    time.sleep(5)
                continue
            if r.status_code == 503 and attempt == 0:
                time.sleep(10)
                continue
            if r.status_code >= 400:
                raise RuntimeError(_hf_error_hint(r.status_code, r.text))
            if want_image:
                if 'image' in r.headers.get('content-type', ''):
                    return _from_bytes(r.content)
                data = r.json()
                img_b64 = data.get('image') if isinstance(data, dict) else None
                if img_b64:
                    return _from_bytes(base64.b64decode(img_b64))
                raise RuntimeError(f'unexpected HF image response for {model}')
            return r.json()
        raise RuntimeError(f'HF request failed for {model}: {last_exc}')

    def gen_image(self, prompt):
        errs = []
        # FLUX/SDXL return 410 on hf-inference now; SD3-medium is still served.
        for model in ('black-forest-labs/FLUX.1-schnell',
                      'stabilityai/stable-diffusion-3-medium-diffusers',
                      'stabilityai/stable-diffusion-xl-base-1.0'):
            try:
                return self._post(model, {'inputs': prompt,
                                          'parameters': {'width': 1024, 'height': 1024,
                                                         'num_inference_steps': 4}},
                                  timeout=240)
            except RuntimeError as e:
                errs.append(f'{model}: {e}')
                if not _model_unavailable(e):
                    raise
        raise RuntimeError(' | '.join(errs))

    def edit_image(self, pil, prompt, strength=0.85):
        b64 = base64.b64encode(_to_png_bytes(pil)).decode()
        attempts = [
            # SD3-medium: still served by hf-inference (SDXL/FLUX return 410)
            ('stabilityai/stable-diffusion-3-medium-diffusers',
             {'image': b64, 'strength': strength, 'guidance_scale': 7.5,
              'num_inference_steps': 28, 'width': 1024, 'height': 1024}),
            ('stabilityai/stable-diffusion-xl-base-1.0',
             {'image': b64, 'strength': strength, 'guidance_scale': 7.5,
              'num_inference_steps': 28, 'width': 1024, 'height': 1024}),
            ('runwayml/stable-diffusion-v1-5-img2img',
             {'image': b64, 'strength': strength, 'guidance_scale': 7.5,
              'num_inference_steps': 30}),
        ]
        errs = []
        for model, params in attempts:
            try:
                return self._post(model, {'inputs': prompt, 'parameters': params},
                                  timeout=300)
            except RuntimeError as e:
                errs.append(f'{model}: {e}')
                if not _model_unavailable(e):
                    raise
        raise RuntimeError(' | '.join(errs))

    def caption(self, pil):
        b64 = base64.b64encode(_to_png_bytes(pil)).decode()
        data = self._post('Salesforce/blip-image-captioning-large',
                          {'inputs': b64}, timeout=120, want_image=False)
        if isinstance(data, list) and data and 'generated_text' in data[0]:
            return data[0]['generated_text']
        raise ValueError('unexpected caption response')


class CloudflareBackend:
    """Cloudflare Workers AI (free tier: 10k neurons/day)."""
    name = 'cloudflare'

    def __init__(self, account_id, token):
        self.base = f'https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run'
        self.headers = {'Authorization': f'Bearer {token}',
                        'Content-Type': 'application/json'}

    def _check(self, r):
        if r.status_code >= 400:
            hint = ''
            if '5018' in r.text or 'not allowed to access' in r.text:
                hint = ('this account is not allowed to run that model (5018) — '
                        'check Workers AI model access in the dashboard.')
            elif r.status_code == 403:
                hint = ('token lacks Workers AI permission — the API token must be '
                        'an Account token with Workers AI Execute/Edit permission.')
            raise RuntimeError(
                f'HTTP {r.status_code}: {hint} {r.text[:300]}'.strip())

    def _result_image(self, data):
        result = (data or {}).get('result') or {}
        img = result.get('image')
        if isinstance(img, str) and img:
            if img.startswith('data:'):
                img = img.split(',', 1)[1]
            return _from_bytes(base64.b64decode(img))
        if isinstance(result.get('images'), list) and result['images']:
            return _image_from_json({'data': result['images']})
        raise ValueError(f'unexpected Workers AI response: {str(data)[:200]}')

    def _run(self, model, payload):
        r = requests.post(f'{self.base}/{model}', headers=self.headers,
                          json=payload, timeout=300)
        self._check(r)
        if 'image' in r.headers.get('content-type', ''):
            return _from_bytes(r.content)
        return self._result_image(r.json())

    def _run_multipart(self, model, prompt, pil):
        """FLUX.2-klein on Workers AI: multipart with the reference image in
        field `input_image_0` (binary), and inputs must be <= 512x512.
        (Sending it as `image` makes CF silently do txt2img instead!)"""
        auth = {'Authorization': self.headers['Authorization']}
        img = pil.convert('RGB')
        img.thumbnail((512, 512))
        files = {'input_image_0': ('view.png', _to_png_bytes(img), 'image/png')}
        data = {'prompt': prompt, 'width': '1024', 'height': '1024'}
        r = requests.post(f'{self.base}/{model}', headers=auth,
                          files=files, data=data, timeout=300)
        self._check(r)
        if 'image' in r.headers.get('content-type', ''):
            return _from_bytes(r.content)
        return self._result_image(r.json())

    def gen_image(self, prompt):
        try:
            return self._run('@cf/black-forest-labs/flux-1-schnell',
                             {'prompt': prompt, 'steps': 4})
        except Exception:
            return self._run('@cf/stabilityai/stable-diffusion-xl-base-1.0',
                             {'prompt': prompt, 'width': 1024, 'height': 1024, 'num_steps': 20})

    def edit_image(self, pil, prompt, strength=0.85):
        errs = []
        for model in ('@cf/black-forest-labs/flux-2-klein-4b',
                      '@cf/black-forest-labs/flux-2-klein-9b'):
            try:
                out = self._run_multipart(model, prompt, pil)
                if not _aligned(pil, out):
                    errs.append(f'{model}: unaligned output rejected')
                    continue
                return out
            except Exception as e:
                errs.append(f'{model}: {str(e)[:220]}')
        try:
            b64 = base64.b64encode(_to_png_bytes(pil)).decode()
            return self._run('@cf/runwayml/stable-diffusion-v1-5-img2img',
                             {'prompt': prompt, 'image': b64, 'strength': strength,
                              'guidance': 7.5, 'steps': 30})
        except Exception as e:
            errs.append(f'sd1.5-img2img: {str(e)[:220]}')
        raise RuntimeError('Cloudflare edits failed: ' + ' | '.join(errs))


def _extract_image(result):
    """Pull the first image (path/URL/dict) out of a Gradio result payload."""
    if isinstance(result, dict):
        if 'data' in result:
            return _extract_image(result['data'])
        out = result.get('path') or result.get('url')
        if out:
            return out
        return None
    if isinstance(result, (list, tuple)):
        if not result:
            return None
        return _extract_image(result[0])
    return result


class GradioKontextBackend:
    """FLUX.1-Kontext-dev Gradio Space (free). Requires gradio_client.

    Actual space signature (app.py inputs):
        [input_image, prompt, seed, randomize_seed, guidance_scale, steps]
        -> outputs [result_image, seed, reuse_button]
    ZeroGPU: anonymous calls hit a strict limit, so when HF_TOKEN is set it
    is passed to the client and the user's own quota is used.
    """
    name = 'gradio-kontext'

    def __init__(self, space_id='black-forest-labs/FLUX.1-Kontext-dev', hf_token=None):
        self.space_id = space_id
        self.hf_token = hf_token
        self._client = None
        self._endpoint = None  # cached (api_name, parameters) discovered from the Space

    def _get_client(self):
        if self._client is None:
            from gradio_client import Client
            try:
                if self.hf_token:
                    self._client = Client(self.space_id, hf_token=self.hf_token)
                else:
                    self._client = Client(self.space_id)
            except TypeError:
                self._client = Client(self.space_id)
        return self._client

    def _discover_endpoint(self, client):
        """Find the real edit endpoint (/infer or similar) + its parameter
        order from the Space API info, instead of guessing api_name."""
        if self._endpoint is not None:
            return self._endpoint
        info = None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                info = client.view_api(return_format='dict')
        except Exception:
            info = None
        if not isinstance(info, dict) or not info.get('named_endpoints'):
            try:
                sub = self.space_id.replace('/', '-').lower()
                r = requests.get(f'https://{sub}.hf.space/gradio_api/info', timeout=60)
                if r.ok:
                    info = r.json()
            except Exception:
                info = None
        endpoints = {}
        if isinstance(info, dict):
            endpoints = info.get('named_endpoints') or {}
        best = None
        for name, ep in endpoints.items():
            params = (ep or {}).get('parameters') or []
            keys = ' '.join(
                str(p.get('parameter_name', '')) + ' ' + str(p.get('label', ''))
                for p in params if isinstance(p, dict)).lower()
            if 'prompt' in keys and len(params) >= 2:
                if best is None or len(params) > len(best[1]):
                    best = (name, params)
        if best is not None:
            self._endpoint = best
        return best

    @staticmethod
    def _param_value(p, path, prompt):
        key = (str(p.get('parameter_name', '')) + ' ' +
               str(p.get('label', ''))).lower()
        if 'random' in key:
            return True
        if 'image' in key:
            return path
        if 'prompt' in key:
            return prompt
        if 'guidance' in key or 'cfg' in key:
            return 2.5
        if 'step' in key:
            return 28
        if 'seed' in key:
            return 0
        if p.get('default') is not None:
            return p['default']
        return None

    def edit_image(self, pil, prompt):
        import tempfile
        client = self._get_client()
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            pil.convert('RGB').save(f.name)
            path = f.name
        attempts = []
        disc = self._discover_endpoint(client)
        if disc is not None:
            api_name, params = disc
            values = [self._param_value(p, path, prompt) for p in params]
            attempts.append(lambda: client.predict(*values, api_name=api_name))
        # fallbacks: correct app.py order (image, prompt, seed, randomize, guidance, steps)
        attempts.append(lambda: client.predict(path, prompt, 0, True, 2.5, 28,
                                               fn_index=0))
        attempts.append(lambda: client.predict(
            input_image=path, prompt=prompt, seed=0, randomize_seed=True,
            guidance_scale=2.5, steps=28))
        if attempts:
            attempts.append(attempts[0])  # one retry (transient queue/quota hiccups)
        errs = []
        try:
            result = None
            for fn in attempts:
                try:
                    result = fn()
                    break
                except Exception as e:
                    errs.append(f'{type(e).__name__}: {str(e)[:200]}')
            if result is None:
                raise RuntimeError('Kontext space call failed: ' + ' | '.join(errs))
            out = _extract_image(result)
            if isinstance(out, str) and out.startswith('http'):
                return _from_bytes(requests.get(out, timeout=300).content)
            if isinstance(out, (str, os.PathLike)):
                return Image.open(out).convert('RGB')
            raise RuntimeError(f'cannot extract image from Kontext result: {str(result)[:200]}')
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def gen_image(self, prompt):
        raise NotImplementedError('Kontext space is edit-only')


class PollinationsBackend:
    """Pollinations.ai — legacy keyless txt2img + real img2img editing via
    gen.pollinations.ai/v1/images/edits (needs a free POLLINATIONS_API_KEY
    from enter.pollinations.ai; model 'kontext')."""
    name = 'pollinations'

    def __init__(self, api_key=None):
        self.api_key = api_key

    def gen_image(self, prompt, w=1024, h=1024):
        url = ('https://image.pollinations.ai/prompt/' +
               urllib.parse.quote(prompt) +
               f'?width={w}&height={h}&nologo=true&model=flux&seed=7')
        headers = {}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        r = requests.get(url, headers=headers, timeout=300)
        r.raise_for_status()
        return _from_bytes(r.content)

    def _host_image_url(self, pil):
        """Upload the view png to a free host, return its public URL
        (the legacy Pollinations img2img endpoint takes image URLs)."""
        data = _to_png_bytes(pil)
        # 1) Pollinations media upload
        try:
            r = requests.post('https://media.pollinations.ai/upload',
                              files={'file': ('view.png', data, 'image/png')},
                              timeout=120)
            if r.ok:
                url = None
                try:
                    j = r.json()
                    stack = [j]
                    while stack and not url:
                        cur = stack.pop()
                        if isinstance(cur, dict):
                            for k in ('url', 'link', 'path'):
                                if isinstance(cur.get(k), str) and cur[k].startswith('http'):
                                    url = cur[k]; break
                            stack.extend(cur.values())
                        elif isinstance(cur, list):
                            stack.extend(cur)
                except Exception:
                    txt = r.text.strip()
                    url = txt if txt.startswith('http') else None
                if url:
                    return url
        except Exception:
            pass
        # 2) Catbox anonymous upload (returns plain-text URL)
        r = requests.post('https://catbox.moe/user/api.php',
                          data={'reqtype': 'fileupload'},
                          files={'fileToUpload': ('view.png', data, 'image/png')},
                          timeout=180)
        r.raise_for_status()
        url = r.text.strip()
        if url.startswith('http'):
            return url
        raise RuntimeError(f'image host upload failed: {r.text[:200]}')

    def _edit_legacy(self, pil, prompt):
        """Keyless: GET image.pollinations.ai/prompt/...?model=kontext&image=<url>
        (anonymous tier ~1 req/15s; output is 1024x1024 in img2img mode)."""
        img_url = self._host_image_url(pil)
        url = 'https://image.pollinations.ai/prompt/' + urllib.parse.quote(prompt)
        headers = {}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        last = None
        for attempt in range(2):
            r = requests.get(url, params={'model': 'kontext', 'image': img_url,
                                          'seed': '7'},
                             headers=headers, timeout=300)
            if r.ok and 'image' in r.headers.get('content-type', ''):
                return _from_bytes(r.content)
            last = RuntimeError(f'HTTP {r.status_code}: {r.text[:200]}')
            if attempt == 0:
                time.sleep(15)  # legacy endpoint is flaky (502s) + rate limit
        raise last

    def edit_image(self, pil, prompt):
        errs = []
        if self.api_key:
            try:
                return self._edit_gen(pil, prompt)
            except Exception as e:
                errs.append(f'gen: {str(e)[:250]}')
        try:
            return self._edit_legacy(pil, prompt)
        except Exception as e:
            errs.append(f'legacy: {type(e).__name__}: {str(e)[:250]}')
        raise RuntimeError('Pollinations edits failed: ' + ' | '.join(errs))

    def _edit_gen(self, pil, prompt):
        errs = []
        for model in ('kontext', 'black-forest-labs/flux.1-kontext-pro'):
            try:
                r = requests.post(
                    'https://gen.pollinations.ai/v1/images/edits',
                    headers={'Authorization': f'Bearer {self.api_key}'},
                    files={'image': ('view.png', _to_png_bytes(pil), 'image/png')},
                    data={'prompt': prompt, 'model': model, 'size': '1024x1024'},
                    timeout=300)
                if r.status_code >= 400:
                    raise RuntimeError(f'HTTP {r.status_code}: {r.text[:250]}')
                return _image_from_json(r.json())
            except Exception as e:
                msg = f'{model}: {type(e).__name__}: {str(e)[:250]}'
                if '402' in str(e):
                    msg += (' [needs $0.03/edit — earn free Quest balance at '
                            'enter.pollinations.ai/quests]')
                errs.append(msg)
        raise RuntimeError('Pollinations edits failed: ' + ' | '.join(errs))


class MockBackend:
    """Deterministic local stand-in used by selftest (no network, no keys).
    Recolours the view so the whole pipeline can be verified offline."""

    name = 'mock'

    def edit_image(self, pil, prompt):
        a = pil.convert('RGB')
        # cheap deterministic transform: warm tint + slight darken on grey bg kept
        import numpy as np
        x = np.array(a).astype(float)
        grey = (np.abs(x - 128).max(2) < 18)
        x[..., 0] = np.clip(x[..., 0] * 1.05, 0, 255)
        x[..., 1] = np.clip(x[..., 1] * 0.82, 0, 255)
        x[..., 2] = np.clip(x[..., 2] * 0.62, 0, 255)
        x[grey] = 128
        return Image.fromarray(x.astype('uint8'))

    def gen_image(self, prompt):
        return Image.new('RGB', (768, 1024), (90, 70, 50))


class ChainedBackend:
    """Try backends in order until one succeeds (per operation)."""

    def __init__(self, backends):
        self.backends = backends
        self.last_errors = []
        self._fails = {}  # (backend_name, op) -> (consecutive_fails, last_ts)

    def _try(self, op, *args):
        # Circuit breaker: a backend that fails twice in a row is skipped
        # for 10 minutes, so a dead backend (410/403/...) does not waste
        # time on every one of the 9 part views.
        errs = []
        now = time.time()
        for b in self.backends:
            fn = getattr(b, op, None)
            if fn is None:
                continue
            key = (b.name, op)
            fails, last_ts = self._fails.get(key, (0, 0.0))
            if fails >= 2 and now - last_ts < 600:
                continue
            try:
                result = fn(*args)
                if op == 'edit_image' and args and hasattr(args[0], 'convert'):
                    if not _aligned(args[0], result):
                        raise RuntimeError(
                            'edit rejected: output not aligned with input render '
                            '(backend may have ignored the image)')
                self._fails[key] = (0, now)
                print(f'[ai] {op} ok via {b.name}', flush=True)
                return result
            except NotImplementedError:
                continue  # backend simply does not offer this operation
            except Exception as e:
                self._fails[key] = (fails + 1, now)
                print(f'[ai] {b.name} failed ({op}): {str(e)[:600]}', flush=True)
                errs.append(f'{b.name}: {type(e).__name__}: {str(e)[:350]}')
        if not errs:
            errs.append('all backends skipped (circuit breaker: failed recently — '
                        'quota/billing; wait a few minutes and retry)')
        self.last_errors = errs
        raise RuntimeError('All AI backends failed for ' + op + ' -> ' + ' | '.join(errs))

    def edit_image(self, pil, prompt):
        return self._try('edit_image', pil, prompt)

    def gen_image(self, prompt):
        return self._try('gen_image', prompt)

    def caption(self, pil):
        return self._try('caption', pil)

    def status(self):
        return [b.name for b in self.backends]


def get_backend(env=None):
    """Build the chained backend from environment variables.

    Order matters: Kontext (proven free editor, daily ZeroGPU quota) first,
    then Pollinations (keyless legacy edits / keyed gen edits), then
    Cloudflare, then HF (currently 402 billing-gated, last resort).
    """
    env = env or os.environ
    backends = []
    try:
        import gradio_client  # noqa: F401
        backends.append(GradioKontextBackend(
            env.get('GRADIO_KONTEXT_SPACE', 'black-forest-labs/FLUX.1-Kontext-dev'),
            hf_token=env.get('HF_TOKEN') or None))
    except Exception:
        pass
    backends.append(PollinationsBackend(env.get('POLLINATIONS_API_KEY') or None))
    if env.get('CF_ACCOUNT_ID') and env.get('CF_API_TOKEN'):
        backends.append(CloudflareBackend(env['CF_ACCOUNT_ID'], env['CF_API_TOKEN']))
    if env.get('HF_TOKEN'):
        backends.append(HFBackend(env['HF_TOKEN']))
    return ChainedBackend(backends)
