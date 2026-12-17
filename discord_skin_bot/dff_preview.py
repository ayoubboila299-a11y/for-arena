"""Resource-bounded DFF inspection and static software previews.

Only single-mesh/single-texture SA pedestrian DFFs are supported. DFFs are
untrusted user input: never parse them in the long-lived Discord process.
"""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys

MAX_DFF_BYTES = 4 * 1024 * 1024
MAX_TEXTURE_BYTES = 12 * 1024 * 1024
TIMEOUT_SECONDS = 35


class PreviewError(ValueError):
    pass


def inspect_and_render(dff_bytes: bytes, texture_bytes: bytes) -> tuple[dict, bytes, bytes]:
    if not dff_bytes or len(dff_bytes) > MAX_DFF_BYTES:
        raise PreviewError('ملف DFF فارغ أو أكبر من 4MB')
    if not texture_bytes or len(texture_bytes) > MAX_TEXTURE_BYTES:
        raise PreviewError('صورة التكستشر فارغة أو أكبر من 12MB')
    payload = json.dumps({'dff': base64.b64encode(dff_bytes).decode(),
                          'texture': base64.b64encode(texture_bytes).decode()}).encode()
    env = {k: os.environ[k] for k in ('PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP') if k in os.environ}
    env.update({'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1', 'PYTHONIOENCODING':'utf-8'})
    try:
        p = subprocess.run([sys.executable, str(Path(__file__).with_name('dff_worker.py'))],
                           input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=TIMEOUT_SECONDS, env=env, check=False)
    except subprocess.TimeoutExpired as exc:
        raise PreviewError('فحص DFF تجاوز الوقت المسموح') from exc
    if p.returncode != 0 or len(p.stdout) > 20 * 1024 * 1024:
        raise PreviewError('تعذر فحص DFF؛ قد يكون تالفًا أو غير مدعوم أو تجاوز حدود الموارد')
    try:
        response = json.loads(p.stdout)
        if not response.get('ok'):
            raise PreviewError(response.get('error', 'ملف غير مدعوم'))
        return response['report'], base64.b64decode(response['views'], validate=True), base64.b64decode(response['uv'], validate=True)
    except PreviewError:
        raise
    except Exception as exc:
        raise PreviewError('تعذر قراءة نتيجة فحص DFF') from exc
