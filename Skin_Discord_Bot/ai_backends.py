"""
Free AI backends for the skin bot (mix of free models, tried in order).

Order (best first):
  1. Hugging Face Inference    (free token)  - SDXL img2img via
     router.huggingface.co/hf-inference (the old api-inference host was
     decommissioned and no longer resolves), BLIP captioning.
  2. Cloudflare Workers AI     (free account) - SDXL txt2img, SD1.5 img2img.
  3. Gradio Space FLUX.1-Kontext-dev          - img2img editing. Uses the
     HF token's ZeroGPU quota when HF_TOKEN is set (anonymous calls hit a
     strict limit). Needs the optional `gradio_client` package.
  4. Pollinations              (no key)       - txt2img only (no img2img),
     kept last; the engine never splats concept images onto the UV.

Every backend exposes: edit_image(pil, prompt) -> pil, gen_image(prompt) -> pil,
and optionally caption(pil) -> str. `get_backend(env)` returns a chained
backend that tries each configured backend in order.
"""
import base64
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
    elif status == 503:
        hint = 'model loading, try again in a bit.'
    else:
        hint = ''
    return f'HTTP {status}: {hint} {body}'.strip()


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
        for model in ('black-forest-labs/FLUX.1-schnell',
                      'stabilityai/stable-diffusion-xl-base-1.0'):
            try:
                return self._post(model, {'inputs': prompt,
                                          'parameters': {'width': 1024, 'height': 1024,
                                                         'num_inference_steps': 4}},
                                  timeout=240)
            except RuntimeError as e:
                errs.append(f'{model}: {e}')
                if 'HTTP 404' not in str(e):
                    raise
        raise RuntimeError(' | '.join(errs))

    def edit_image(self, pil, prompt, strength=0.88):
        b64 = base64.b64encode(_to_png_bytes(pil)).decode()
        attempts = [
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
                if 'HTTP 404' not in str(e):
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

    def _run(self, model, payload):
        r = requests.post(f'{self.base}/{model}', headers=self.headers,
                          json=payload, timeout=300)
        if r.status_code >= 400:
            hint = ''
            if r.status_code == 403:
                hint = ('token lacks Workers AI permission — the API token must be '
                        'an Account token with Workers AI Execute/Edit permission.')
            raise RuntimeError(
                f'HTTP {r.status_code}: {hint} {r.text[:300]}'.strip())
        if 'image' in r.headers.get('content-type', ''):
            return _from_bytes(r.content)
        data = r.json()
        img_b64 = (data.get('result') or {}).get('image')
        if img_b64:
            return _from_bytes(base64.b64decode(img_b64))
        raise ValueError(f'unexpected Workers AI response for {model}')

    def gen_image(self, prompt):
        return self._run('@cf/stabilityai/stable-diffusion-xl-base-1.0',
                         {'prompt': prompt, 'width': 1024, 'height': 1024, 'num_steps': 20})

    def edit_image(self, pil, prompt, strength=0.85):
        b64 = base64.b64encode(_to_png_bytes(pil)).decode()
        return self._run('@cf/runwayml/stable-diffusion-v1-5-img2img',
                         {'prompt': prompt, 'image': b64, 'strength': strength,
                          'guidance': 7.5, 'steps': 30})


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

    def edit_image(self, pil, prompt):
        import tempfile
        client = self._get_client()
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            pil.convert('RGB').save(f.name)
            path = f.name
        attempts = [
            # matches app.py: (image, prompt, seed, randomize_seed, guidance, steps)
            lambda: client.predict(path, prompt, 0, True, 2.5, 28),
            # named-parameter form (gradio_client >= 1.3)
            lambda: client.predict(input_image=path, prompt=prompt, seed=0,
                                   randomize_seed=True, guidance_scale=2.5, steps=28),
            # very old spaces exposed /infer with (image, prompt, randomize, seed, guidance)
            lambda: client.predict(path, prompt, True, 0, 1.0, api_name='/infer'),
        ]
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
    """Pollinations.ai — keyless text-to-image (no img2img endpoint)."""
    name = 'pollinations'

    def gen_image(self, prompt, w=1024, h=1024):
        url = ('https://image.pollinations.ai/prompt/' +
               urllib.parse.quote(prompt) +
               f'?width={w}&height={h}&nologo=true&model=flux&seed=7')
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        return _from_bytes(r.content)

    def edit_image(self, pil, prompt):
        raise NotImplementedError('Pollinations has no img2img endpoint')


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

    def _try(self, op, *args):
        errs = []
        for b in self.backends:
            fn = getattr(b, op, None)
            if fn is None:
                continue
            try:
                return fn(*args)
            except NotImplementedError:
                continue  # backend simply does not offer this operation
            except Exception as e:
                errs.append(f'{b.name}: {type(e).__name__}: {str(e)[:350]}')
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
    """Build the chained backend from environment variables."""
    env = env or os.environ
    backends = []
    if env.get('HF_TOKEN'):
        backends.append(HFBackend(env['HF_TOKEN']))
    if env.get('CF_ACCOUNT_ID') and env.get('CF_API_TOKEN'):
        backends.append(CloudflareBackend(env['CF_ACCOUNT_ID'], env['CF_API_TOKEN']))
    # Kontext space is free; passing HF_TOKEN uses the user's ZeroGPU quota
    # instead of the very strict anonymous limit.
    try:
        import gradio_client  # noqa: F401
        backends.append(GradioKontextBackend(
            env.get('GRADIO_KONTEXT_SPACE', 'black-forest-labs/FLUX.1-Kontext-dev'),
            hf_token=env.get('HF_TOKEN') or None))
    except Exception:
        pass
    backends.append(PollinationsBackend())
    return ChainedBackend(backends)
