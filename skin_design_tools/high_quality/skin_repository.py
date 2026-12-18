"""Fetch MTA skin model assets by MTA skin ID."""
from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import aiohttp

CATALOG_URL = "https://raw.githubusercontent.com/kewka/sa-skins/main/data/mta.json"
SAMP_CATALOG_URL = "https://raw.githubusercontent.com/kewka/sa-skins/main/data/samp.json"
ASSET_BASE_URL = "https://raw.githubusercontent.com/kewka/sa-skins/main/public/skins"
DFF_BASE_URL = os.getenv("SKIN_DFF_BASE_URL", ASSET_BASE_URL).strip().rstrip("/") or ASSET_BASE_URL
TXD_BASE_URL = (
    os.getenv(
        "SKIN_TXD_BASE_URL",
        "https://raw.githubusercontent.com/ayoubboila299-a11y/for-arena/c0d8ad078e026d8140f56b0825934c87386d7de2/remasted%20skins%20for%20FP%20Bot",
    )
    .strip()
    .rstrip("/")
)
FALLBACK_TXD_BASE_URL = os.getenv("SKIN_TXD_FALLBACK_BASE_URL", DFF_BASE_URL).strip().rstrip("/") or DFF_BASE_URL
MAX_CATALOG_BYTES = 512 * 1024
# Optional network safety cap; unset or 0 means no artificial asset-size cap.
MAX_ASSET_BYTES = int(os.getenv("SKIN_MAX_ASSET_BYTES", "0"))
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=45, connect=10, sock_read=30)


class SkinRepositoryError(ValueError):
    """An ID is unsupported or the skin assets could not be loaded."""


_CATALOG: dict[int, str] | None = None
_CATALOG_LOCK = asyncio.Lock()


async def _read_limited_response(session: aiohttp.ClientSession, url: str, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async with session.get(url, headers={"User-Agent": "ProFashion-Bot/1.0"}) as response:
        if response.status == 404:
            raise SkinRepositoryError("لم يتم العثور على هذا السكن، تأكد من الرقم وحاول مرة أخرى.")
        if response.status != 200:
            raise SkinRepositoryError("تعذر الوصول لقائمة السكنات حاليًا، يرجى المحاولة بعد قليل.")
        if response.content_length is not None and response.content_length > limit:
            raise SkinRepositoryError("حجم ملفات السكن يتجاوز الحد المسموح.")
        async for chunk in response.content.iter_chunked(64 * 1024):
            total += len(chunk)
            if total > limit:
                raise SkinRepositoryError("حجم بيانات السكن يتجاوز الحد المسموح.")
            chunks.append(chunk)
    return b"".join(chunks)


async def get_skin_catalog() -> dict[int, str]:
    """Return the MTA ID -> model slug map, filling missing IDs (e.g. 5=bb) from samp.json."""
    global _CATALOG
    if _CATALOG is not None:
        return dict(_CATALOG)

    async with _CATALOG_LOCK:
        if _CATALOG is not None:
            return dict(_CATALOG)
        try:
            async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
                raw = await _read_limited_response(session, CATALOG_URL, MAX_CATALOG_BYTES)
                samp_raw: bytes | None = None
                try:
                    samp_raw = await _read_limited_response(session, SAMP_CATALOG_URL, MAX_CATALOG_BYTES)
                except Exception:
                    samp_raw = None
            rows = json.loads(raw.decode("utf-8"))
        except SkinRepositoryError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SkinRepositoryError("تعذر تحميل قائمة السكنات حاليًا، يرجى المحاولة بعد قليل.") from exc

        catalog: dict[int, str] = {}
        if not isinstance(rows, list):
            raise SkinRepositoryError("تعذر قراءة قائمة السكنات، يرجى المحاولة بعد قليل.")
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                skin_id = int(row["id"])
                model = str(row["model"]).casefold()
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= skin_id <= 312 and re.fullmatch(r"[a-z0-9_-]{1,48}", model):
                catalog[skin_id] = model
        if samp_raw is not None:
            try:
                samp_rows = json.loads(samp_raw.decode("utf-8"))
                if isinstance(samp_rows, list):
                    for row in samp_rows:
                        if not isinstance(row, dict):
                            continue
                        try:
                            skin_id = int(row["id"])
                            model = str(row["model"]).casefold()
                        except (KeyError, TypeError, ValueError):
                            continue
                        if 0 <= skin_id <= 312 and re.fullmatch(r"[a-z0-9_-]{1,48}", model):
                            catalog.setdefault(skin_id, model)
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
        if not catalog:
            raise SkinRepositoryError("لا توجد سكنات متاحة حاليًا، يرجى المحاولة بعد قليل.")
        _CATALOG = catalog
        return dict(catalog)


def _has_valid_header(path: Path, expected_chunk: int) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(4)
    except OSError:
        return False
    return len(header) == 4 and int.from_bytes(header, "little") == expected_chunk


async def _download_asset(
    session: aiohttp.ClientSession,
    url: str,
    destination: Path,
    expected_chunk: int,
) -> None:
    temporary = destination.with_name(destination.name + ".part")
    total = 0
    try:
        async with session.get(url, headers={"User-Agent": "ProFashion-Bot/1.0"}) as response:
            if response.status == 404:
                raise SkinRepositoryError("ملفات هذا السكن غير متوفرة حاليًا، جرّب رقم سكن آخر.")
            if response.status != 200:
                raise SkinRepositoryError("تعذر تجهيز ملفات السكن حاليًا، يرجى المحاولة بعد قليل.")
            if MAX_ASSET_BYTES > 0 and response.content_length is not None and response.content_length > MAX_ASSET_BYTES:
                raise SkinRepositoryError("حجم ملف السكن يتجاوز الحد المسموح.")
            with temporary.open("wb") as stream:
                async for chunk in response.content.iter_chunked(64 * 1024):
                    total += len(chunk)
                    if MAX_ASSET_BYTES > 0 and total > MAX_ASSET_BYTES:
                        raise SkinRepositoryError("حجم ملف السكن يتجاوز الحد المسموح.")
                    stream.write(chunk)
        if total < 12 or not _has_valid_header(temporary, expected_chunk):
            raise SkinRepositoryError("تعذر التحقق من ملف السكن المطلوب، جرّب رقم سكن آخر.")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


async def _download_txd(
    session: aiohttp.ClientSession,
    model: str,
    destination: Path,
) -> None:
    primary_url = f"{TXD_BASE_URL}/{model}.txd"
    fallback_url = f"{FALLBACK_TXD_BASE_URL}/{model}.txd"
    try:
        await _download_asset(session, primary_url, destination, 0x16)
    except (SkinRepositoryError, aiohttp.ClientError, asyncio.TimeoutError):
        if fallback_url == primary_url:
            raise
        await _download_asset(session, fallback_url, destination, 0x16)


async def download_skin_assets(skin_id: int, output_dir: str | Path) -> tuple[Path, Path, str]:
    """Download and cache the paired DFF/TXD for an MTA skin ID in output_dir."""
    try:
        skin_id = int(skin_id)
    except (TypeError, ValueError) as exc:
        raise SkinRepositoryError("يرجى إدخال رقم سكن صحيح بين 0 و 312.") from exc
    if not 0 <= skin_id <= 312:
        raise SkinRepositoryError("رقم السكن يجب أن يكون بين 0 و 312.")

    catalog = await get_skin_catalog()
    model = catalog.get(skin_id)
    if model is None:
        raise SkinRepositoryError("رقم السكن غير متوفر، جرّب رقمًا آخر من قائمة السكنات.")

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    dff_path = folder / f"remote_{skin_id}_{model}.dff"
    txd_path = folder / f"remote_{skin_id}_{model}.txd"
    if _has_valid_header(dff_path, 0x10) and _has_valid_header(txd_path, 0x16):
        return dff_path, txd_path, model

    dff_url = f"{DFF_BASE_URL}/{model}.dff"
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            await asyncio.gather(
                _download_asset(session, dff_url, dff_path, 0x10),
                _download_txd(session, model, txd_path),
            )
    except SkinRepositoryError:
        raise
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
        raise SkinRepositoryError("تعذر تجهيز ملفات السكن حاليًا، يرجى المحاولة بعد قليل.") from exc
    return dff_path, txd_path, model
