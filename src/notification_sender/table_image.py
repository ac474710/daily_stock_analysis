# -*- coding: utf-8 -*-
"""
Telegram Markdown 表格处理。

Telegram Bot API 不支持 Markdown 表格渲染，原始 |---| 会原样显示。
本模块在发送前处理报告中的 Markdown 表格：
- 宽表（>=5 列，如 10 列的「当日行情」）：渲染成表格图片（PNG），
  由调用方按原文顺序分段发送（表前文字 -> 图片 -> 表后文字），
  表格回到段落中应在的位置，不留占位文字；
- 窄表（<=4 列）：转成逐行键值对文本，手机上易读。

图片渲染用 Pillow。中文字体解析顺序：
1. 系统字体目录中的 Noto CJK / 文泉驿等；
2. Google Fonts 按需子集 TTF（只含表格用到的字形，体积小）；
3. 都失败则返回 None，调用方降级为等宽代码块文本表格。
"""

import io
import logging
import os
import re
import tempfile
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

_WIDE_TABLE_MIN_COLS = 5
_FONT_CACHE: dict = {}

# ---------------------------------------------------------------------------
# Markdown 表格解析
# ---------------------------------------------------------------------------

_SEPARATOR_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")


def _split_row(line: str) -> List[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [cell.strip() for cell in text.split("|")]


def _is_table_row(line: str) -> bool:
    return "|" in line and bool(line.strip())


def _is_separator_row(line: str) -> bool:
    if "|" not in line or "-" not in line:
        return False
    cells = _split_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{1,}:?", c or "-") for c in cells)


def _clean_cell(text: str) -> str:
    """去掉单元格里的 Markdown 强调标记，图片/键值对里不需要。"""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = text.replace("`", "")
    return text.strip()


# ---------------------------------------------------------------------------
# 窄表 -> 键值对文本
# ---------------------------------------------------------------------------

def _small_table_to_text(headers: List[str], rows: List[List[str]]) -> str:
    headers = [_clean_cell(h) for h in headers]
    lines: List[str] = []
    if len(headers) == 2:
        for row in rows:
            key = _clean_cell(row[0]) if row else ""
            value = _clean_cell(row[1]) if len(row) > 1 else ""
            lines.append(f"• {key}：{value}")
    elif len(rows) == 1:
        for header, value in zip(headers, rows[0]):
            lines.append(f"• {header}：{_clean_cell(value)}")
    else:
        for row in rows:
            parts = [
                f"{header}：{_clean_cell(value)}"
                for header, value in zip(headers, row)
            ]
            lines.append("• " + "｜".join(parts))
    return "\n".join(lines)


def _wide_table_to_pre(headers: List[str], rows: List[List[str]]) -> str:
    """图片渲染失败时的降级：转置成键值对（宽表单行数据最常见）。"""
    return _small_table_to_text(headers, rows)


# ---------------------------------------------------------------------------
# 字体解析
# ---------------------------------------------------------------------------

_SYSTEM_FONT_GLOBS = (
    "/usr/share/fonts/**/NotoSansCJK*.ttc",
    "/usr/share/fonts/**/NotoSansCJK*.otf",
    "/usr/share/fonts/**/NotoSerifCJK*.ttc",
    "/usr/share/fonts/**/wqy*.ttc",
    "/usr/share/fonts/**/wqy*.ttf",
    "/usr/share/fonts/**/DroidSansFallback*.ttf",
    "/usr/share/fonts/**/uming*.ttc",
)


def _find_system_cjk_font() -> Optional[str]:
    import glob

    for pattern in _SYSTEM_FONT_GLOBS:
        for path in sorted(glob.glob(pattern, recursive=True)):
            return path
    return None


def _download_subset_font(chars: str) -> Optional[str]:
    """
    从 Google Fonts 下载只含所需字形的 Noto Sans SC 子集 TTF。
    用旧 UA 请求 css2 接口可拿到 ttf 直链（Pillow 不支持 woff2）。
    """
    import urllib.parse

    import requests

    unique = "".join(sorted(set(chars)))
    if not unique:
        return None
    cache_key = hash(unique)
    if cache_key in _FONT_CACHE:
        return _FONT_CACHE[cache_key]
    try:
        css_url = (
            "https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400"
            f"&text={urllib.parse.quote(unique)}"
        )
        css = requests.get(
            css_url,
            headers={"User-Agent": "Mozilla/4.0"},
            timeout=15,
        ).text
        match = re.search(r"url\((https://[^)]+)\)\s*format\('truetype'\)", css)
        if not match:
            logger.warning("Google Fonts subset CSS has no ttf url")
            return None
        font_bytes = requests.get(match.group(1), timeout=30).content
        if len(font_bytes) < 1024:
            return None
        fd, path = tempfile.mkstemp(suffix=".ttf", prefix="noto-sc-subset-")
        with os.fdopen(fd, "wb") as fh:
            fh.write(font_bytes)
        _FONT_CACHE[cache_key] = path
        logger.info("Downloaded Noto Sans SC subset font (%d bytes)", len(font_bytes))
        return path
    except Exception as exc:  # noqa: BLE001 - font is best-effort
        logger.warning("Subset font download failed: %s", exc)
        return None


def _resolve_font_path(sample_text: str) -> Optional[str]:
    return _find_system_cjk_font() or _download_subset_font(sample_text)


# ---------------------------------------------------------------------------
# 表格图片渲染
# ---------------------------------------------------------------------------

def render_table_png(
    headers: List[str],
    rows: List[List[str]],
    title: str = "",
) -> Optional[bytes]:
    """把表格渲染成 PNG 图片字节；失败返回 None。"""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        logger.warning("Pillow not installed, cannot render table image")
        return None

    headers = [_clean_cell(h) for h in headers]
    rows = [[_clean_cell(c) for c in row] for row in rows]
    title = re.sub(r"[^\w\s\u4e00-\u9fff·()（）\-]", "", _clean_cell(title)).strip()

    sample = title + "".join(headers) + "".join(c for row in rows for c in row)
    font_path = _resolve_font_path(sample)
    if not font_path:
        logger.warning("No CJK font available for table image")
        return None

    try:
        scale = 2  # 高清渲染，手机上放大也清晰
        font_size = 15 * scale
        title_size = 17 * scale
        pad_x = 12 * scale
        pad_y = 8 * scale
        font = ImageFont.truetype(font_path, font_size)
        title_font = ImageFont.truetype(font_path, title_size)

        probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))

        def text_w(text: str, fnt) -> int:
            return int(probe.textlength(text, font=fnt))

        col_widths = []
        for idx, header in enumerate(headers):
            width = text_w(header, font)
            for row in rows:
                if idx < len(row):
                    width = max(width, text_w(row[idx], font))
            col_widths.append(width + pad_x * 2)

        row_h = font_size + pad_y * 2
        title_h = (title_size + pad_y * 2) if title else 0
        table_w = sum(col_widths)
        table_h = title_h + row_h * (1 + len(rows))

        img = Image.new("RGB", (table_w, table_h), "white")
        draw = ImageDraw.Draw(img)

        y = 0
        if title:
            draw.rectangle([0, 0, table_w, title_h], fill=(31, 41, 55))
            draw.text(
                (pad_x, (title_h - title_size) // 2 - 2 * scale),
                title,
                font=title_font,
                fill="white",
            )
            y = title_h

        # 表头
        draw.rectangle([0, y, table_w, y + row_h], fill=(243, 244, 246))
        x = 0
        for idx, header in enumerate(headers):
            draw.text(
                (x + (col_widths[idx] - text_w(header, font)) // 2,
                 y + (row_h - font_size) // 2 - 2 * scale),
                header,
                font=font,
                fill=(55, 65, 81),
            )
            x += col_widths[idx]
        y += row_h

        # 数据行（涨跌列红绿着色：A 股习惯红涨绿跌）
        for r_idx, row in enumerate(rows):
            if r_idx % 2 == 1:
                draw.rectangle([0, y, table_w, y + row_h], fill=(249, 250, 251))
            x = 0
            for idx, cell in enumerate(row):
                color = (17, 24, 39)
                header = headers[idx] if idx < len(headers) else ""
                if any(k in header for k in ("涨跌", "change")) or cell.endswith("%"):
                    num = re.search(r"[+-]?\d+(?:\.\d+)?", cell)
                    if num:
                        value = float(num.group())
                        if value > 0:
                            color = (220, 38, 38)
                        elif value < 0:
                            color = (22, 163, 74)
                draw.text(
                    (x + (col_widths[idx] - text_w(cell, font)) // 2,
                     y + (row_h - font_size) // 2 - 2 * scale),
                    cell,
                    font=font,
                    fill=color,
                )
                x += col_widths[idx]
            y += row_h

        # 网格线
        line_color = (229, 231, 235)
        x = 0
        for width in col_widths:
            draw.line([(x, title_h), (x, table_h)], fill=line_color, width=scale)
            x += width
        draw.line([(table_w - scale, title_h), (table_w - scale, table_h)],
                  fill=line_color, width=scale)
        yy = title_h
        for _ in range(len(rows) + 2):
            draw.line([(0, yy), (table_w, yy)], fill=line_color, width=scale)
            yy += row_h

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception as exc:  # noqa: BLE001 - image is best-effort
        logger.warning("Table image render failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# 正文处理入口
# ---------------------------------------------------------------------------

def process_telegram_tables(
    text: str,
) -> Tuple[str, List[Tuple[str, bytes]]]:
    """
    兼容旧接口：返回 (正文, [(图片说明, PNG 字节), ...])。

    新发送路径请用 split_telegram_segments 按原文顺序分段发送；
    本函数仅供仍需「正文+图片列表」的调用方，正文里宽表位置
    放键值对降级文本，不再留占位说明。
    """
    segments = split_telegram_segments(text)
    parts: List[str] = []
    images: List[Tuple[str, bytes]] = []
    for kind, payload in segments:
        if kind == "image":
            caption, png, fallback = payload
            images.append((caption, png))
            parts.append(fallback)
        else:
            parts.append(payload)
    return "\n\n".join(parts), images


# ---------------------------------------------------------------------------
# 分段切分入口（表格图片回到原文位置）
# ---------------------------------------------------------------------------

# segment 形如 ("text", 正文) 或 ("image", (说明, PNG字节, 降级文本))
TelegramSegment = Tuple[str, object]


def split_telegram_segments(text: str) -> List[TelegramSegment]:
    """
    按宽表出现位置把正文切成有序分段，供调用方逐条顺序发送：
    表前文字 -> 表格图片 -> 表后文字，多张表依次切分，
    表格回到段落中应在的位置，不留占位文字。

    窄表转键值对文本留在正文内；宽表渲染失败时降级为键值对
    文本原位留在正文内。image 分段携带降级文本，调用方
    sendPhoto 失败时把降级文本原位发为文字，不整轮失败。
    """
    lines = text.split("\n")
    segments: List[TelegramSegment] = []
    buf: List[str] = []
    last_stock_heading = ""
    last_heading = ""
    i = 0
    in_code_block = False

    def flush_text() -> None:
        chunk = "\n".join(buf).strip("\n")
        buf.clear()
        if chunk.strip():
            segments.append(("text", chunk))

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            buf.append(line)
            i += 1
            continue
        if in_code_block:
            buf.append(line)
            i += 1
            continue

        heading = _HEADING_RE.match(line.strip())
        if heading:
            last_heading = _clean_cell(heading.group(1))
            if re.search(r"\([A-Za-z0-9.]{2,}\)\s*$", last_heading):
                last_stock_heading = last_heading
            buf.append(line)
            i += 1
            continue

        if (
            _is_table_row(line)
            and i + 1 < len(lines)
            and _is_separator_row(lines[i + 1])
        ):
            headers = _split_row(line)
            rows: List[List[str]] = []
            j = i + 2
            while j < len(lines) and _is_table_row(lines[j]) and not _is_separator_row(lines[j]):
                rows.append(_split_row(lines[j]))
                j += 1

            if len(headers) >= _WIDE_TABLE_MIN_COLS:
                title = last_stock_heading or last_heading
                if last_heading and last_stock_heading and last_heading not in title:
                    title = f"{last_stock_heading} · {last_heading}"
                fallback = _wide_table_to_pre(headers, rows)
                png = render_table_png(headers, rows, title=title)
                if png:
                    flush_text()
                    segments.append(("image", (title, png, fallback)))
                else:
                    buf.append(fallback)
            else:
                buf.append(_small_table_to_text(headers, rows))
            i = j
            continue

        buf.append(line)
        i += 1

    flush_text()
    return segments
