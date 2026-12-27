"""
Free AI backends for the skin bot (mix of free models, tried in order).

Order (best first):
  1. Hugging Face Inference API  (free token)  - FLUX.1-schnell (txt2img),
     SDXL img2img, BLIP captioning.
  2. Cloudflare Workers AI       (free account) - SDXL txt2img, SD1.5 img2img.
  3. Gradio Space FLUX.1-Kontext (no key)      - img2img editing. Needs the
     optional `gradio_client` package.
  4. Pollinations                (no key)      - txt2img concept images only.

Every backend exposes: edit_image(pil, prompt) -> pil, gen_image(prompt) -> pil,
and optionally caption(pil) -> str. `get_backend(env)` returns a chained
backend that tries each configured backend in order.
"""
import base64
import io
import os
import urllib.parse

import requests
from PIL import Image


def _to_png_bytes(pil):
    buf = io.BytesIO()
    pil.convert('RGB').save(buf, format='PNG')
    return buf.getvalue()


def _from_bytes(data):
    return Image.open(io.BytesIO(data)).convert('RGB')


class HFBackend:
    """Hugging Face Inference API (free token from huggingface.co)."""
    name = 'huggingface'

    def __init__(self, token):
        self.token = token
        self.api = 'https://api-inference.huggingface.co/models'

    def _headers(self):
        return {'Authorization': f'Bearer {self.token}'}

    def gen_image(self, prompt):
        r = requests.post(
            f'{self.api}/black-forest-labs/FLUX.1-schnell',
            headers=self._headers(),
            json={'inputs': prompt,
                  'parameters': {'width': 1024, 'height': 1024, 'num_inference_steps': 4}},
            timeout=240)
        r.raise_for_status()
        return _from_bytes(r.content)

    def edit_image(self, pil, prompt, strength=0.88):
        b64 = base64.b64encode(_to_png_bytes(pil)).decode()
        r = requests.post(
            f'{self.api}/stabilityai/stable-diffusion-xl-base-1.0',
            headers=self._headers(),
            json={'inputs': prompt,
                  'parameters': {'image': b64, 'strength': strength,
                                 'guidance_scale': 7.5, 'num_inference_steps': 28,
                                 'width': 1024, 'height': 1024}},
            timeout=300)
        r.raise_for_status()
        return _from_bytes(r.content)

    def caption(self, pil):
        b64 = base64.b64encode(_to_png_bytes(pil)).decode()
        r = requests.post(
            f'{self.api}/Salesforce/blip-image-captioning-large',
            headers=self._headers(),
            json={'inputs': b64},
            timeout=120)
        r.raise_for_status()
        data = r.json()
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
        r.raise_for_status()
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


class GradioKontextBackend:
    """FLUX.1-Kontext-dev Gradio Space (free, no key). Requires gradio_client."""
    name = 'gradio-kontext'

    def __init__(self, space_id='black-forest-labs/FLUX.1-Kontext-dev'):
        self.space_id = space_id
        self._client = None

    def _get_client(self):
        if self._client is None:
            from gradio_client import Client
            self._client = Client(self.space_id)
        return self._client

    def edit_image(self, pil, prompt):
        import tempfile
        client = self._get_client()
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            pil.convert('RGB').save(f.name)
            path = f.name
        # Kontext space signature: (image, prompt, randomize_seed, seed, guidance_scale)
        try:
            result = client.predict(path, prompt, True, 0, 1.0, api_name='/infer')
        except TypeError:
            result = client.predict(path, prompt, api_name='/infer')
        out = result[0] if isinstance(result, (list, tuple)) else result
        if isinstance(out, dict):
            out = out.get('path') or out.get('url')
        if isinstance(out, str) and out.startswith('http'):
            return _from_bytes(requests.get(out, timeout=300).content)
        return Image.open(out).convert('RGB')

    def gen_image(self, prompt):
        raise NotImplementedError('Kontext space is edit-only')


class PollinationsBackend:
    """Pollinations.ai — keyless text-to-image (concept images / fallback)."""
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
        arr = a.load()
        w, h = a.size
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

    def _try(self, op, *args):
        errs = []
        for b in self.backends:
            fn = getattr(b, op, None)
            if fn is None:
                continue
            try:
                return fn(*args)
            except Exception as e:
                errs.append(f'{b.name}: {type(e).__name__}: {e}')
        raise RuntimeError('All AI backends failed for ' + op + ' -> ' + ' | '.join(errs[:3]))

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
    # Gradio Kontext space is free and keyless: always available if installed.
    try:
        import gradio_client  # noqa: F401
        backends.append(GradioKontextBackend(
            env.get('GRADIO_KONTEXT_SPACE', 'black-forest-labs/FLUX.1-Kontext-dev')))
    except Exception:
        pass
    backends.append(PollinationsBackend())
    return ChainedBackend(backends)
