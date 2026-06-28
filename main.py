#!/usr/bin/env python3
"""
超星答题助手 VPS 代理
端口: 8089
依赖: pip install fastapi uvicorn httpx fonttools pillow numpy
"""

from __future__ import annotations
import base64
import io
import logging

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── 日志 ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('/var/log/ds-proxy.log'),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(title="DS Proxy", version="3.0")

# 像素匹配参考矩阵缓存（每个字体一个矩阵）
_ref_mats:  list  = []   # list[np.ndarray]，每个元素形状 (N, SIZE²)
_ref_chars: list  = []   # list[str]，所有字体共用同一字符列表

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 系统提示 ──────────────────────────────────────────────────────────────────
_SYS_BASE = (
    "你是超星学习通答题助手。直接给出答案，不要任何解释或多余文字。\n"
    "【单选题】只写一个字母，如：C\n"
    "【多选题】写出全部正确选项并升序排列，如：ABD（不能遗漏任何正确项）\n"
    "【判断题】只写「正确」或「错误」\n"
    "【填空题】直接填写答案，不超过15字\n"
    "【简答题】简洁分点，不超过80字\n"
    "注意：题目中可能含少量乱码字符，请根据上下文和学科知识推断正确含义后作答。\n"
)
SYS_PLAIN    = _SYS_BASE + "不要解释。\n"
SYS_ANALYSIS = _SYS_BASE + "如需解析，答案后换行写「【解析】」加不超过20字的说明。\n"

# ── 请求模型 ──────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    api_key:  str
    question: str
    model:    str  = "deepseek-chat"
    analysis: bool = False

class DecryptRequest(BaseModel):
    text: list[str]
    b64:  str

# ── /api/ask ──────────────────────────────────────────────────────────────────
@app.post("/api/ask")
async def ask(req: AskRequest, request: Request):
    client_ip = request.client.host
    log.info(f"[ask] from={client_ip} model={req.model} q_len={len(req.question)}")

    system = SYS_ANALYSIS if req.analysis else SYS_PLAIN

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {req.api_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model":       req.model,
                "messages":    [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": req.question},
                ],
                "stream":      False,
                "max_tokens":  500,
                "temperature": 0.1,
            },
        )

    data   = resp.json()
    msg    = data["choices"][0]["message"]
    # 思考模型（R1 / V4 thinking）有时 content 为空，答案在 reasoning_content 末尾
    answer = (msg.get("content") or "").strip()
    if not answer:
        reasoning = (msg.get("reasoning_content") or "")
        lines  = [l.strip() for l in reasoning.split('\n') if l.strip()]
        answer = lines[-1] if lines else ""
        if answer:
            log.info(f"[ask] fallback to reasoning_content tail: {answer!r}")
    tokens = data.get("usage", {}).get("total_tokens", 0)
    log.info(f"[ask] ok tokens={tokens} ans_len={len(answer)}")
    return {"answer": answer, "tokens": tokens}

# ── /api/decrypt ──────────────────────────────────────────────────────────────
#
# 两阶段解密策略：
#   阶段1 — 字形名解码（准确率100%）
#     超星字体的 cmap 条目通常命名为 "uniXXXX"，其中 XXXX 是真实 Unicode 码位。
#     直接从字形名读出目标字符，无需渲染。
#
#   阶段2 — 像素余弦相似度匹配（阶段1未覆盖的乱码字回退）
#     将乱码字用自定义字体渲染，与参考字体渲染的全部 CJK 统一汉字做矩阵余弦相似度，
#     取最相似者。参考矩阵首次构建后全局缓存，后续请求直接复用。
#
# ─────────────────────────────────────────────────────────────────────────────

SIZE = 48  # 渲染尺寸（像素）

# 多字体投票：超星字体可能基于其中之一，三票取最高综合得分
REF_FONTS = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',   # Noto Sans SC（最可能匹配）
    '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc',  # Noto Serif SC
    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',           # WQY 兜底
]


def _render_char(ch: str, font) -> "np.ndarray":
    """将单个字符渲染为归一化灰度向量。"""
    from PIL import Image, ImageDraw
    import numpy as np
    img = Image.new('L', (SIZE, SIZE), 0)
    ImageDraw.Draw(img).text((SIZE // 2, SIZE // 2), ch, fill=255, font=font, anchor='mm')
    arr = np.array(img, dtype=np.float32).ravel()
    norm = np.linalg.norm(arr)
    return arr / norm if norm > 1e-6 else arr


def _gb2312_chars() -> list[str]:
    """GB2312 全部字符（约 6763 个）。"""
    chars = []
    seen: set[str] = set()
    for b1 in range(0xA1, 0xF8):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes([b1, b2]).decode('gb2312')
                if ch not in seen:
                    seen.add(ch)
                    chars.append(ch)
            except Exception:
                pass
    return chars


def _ensure_ref_matrix():
    """首次调用时为每个参考字体各建一个归一化矩阵，全局缓存。"""
    global _ref_mats, _ref_chars
    if _ref_mats:
        return

    from PIL import ImageFont
    import numpy as np

    candidates = _gb2312_chars()
    # 第一轮：收集每个字体能渲染的字符集
    font_vecs: list[tuple[list[str], list]] = []   # [(chars, vecs), ...]
    for font_path in REF_FONTS:
        try:
            ref_font = ImageFont.truetype(font_path, SIZE)
        except Exception as e:
            log.warning(f"[decrypt] cannot load font {font_path}: {e}")
            continue

        vecs, chars = [], []
        for ch in candidates:
            v = _render_char(ch, ref_font)
            if v.sum() > 20:
                vecs.append(v)
                chars.append(ch)

        if vecs:
            font_vecs.append((chars, vecs))
            log.info(f"[decrypt] ref font {font_path.split('/')[-1]}: {len(chars)} chars")

    if not font_vecs:
        raise RuntimeError("没有可用的参考字体")

    # 取所有字体的字符交集，保证各矩阵行数一致
    common_set = set(font_vecs[0][0])
    for chars, _ in font_vecs[1:]:
        common_set &= set(chars)
    common_chars = [ch for ch in candidates if ch in common_set]  # 保序
    log.info(f"[decrypt] common chars across {len(font_vecs)} fonts: {len(common_chars)}")

    for chars, vecs in font_vecs:
        idx_map = {ch: i for i, ch in enumerate(chars)}
        common_vecs = [vecs[idx_map[ch]] for ch in common_chars]
        mat = np.stack(common_vecs)   # (N_common, SIZE²)
        _ref_mats.append(mat)

    _ref_chars = common_chars
    log.info(f"[decrypt] ref ready: {len(_ref_chars)} chars × {len(_ref_mats)} fonts, shape={_ref_mats[0].shape}")


def _decode_by_glyph_name(cmap: dict) -> dict[str, str]:
    """
    阶段1：从字形名推断真实字符。
    超星常见格式：uniXXXX / uniXXXXXX（4~6 位十六进制）
    返回 {乱码字符: 真实字符}
    """
    char_map: dict[str, str] = {}
    for cp, glyph_name in cmap.items():
        src = chr(cp)
        upper = glyph_name.upper()
        if not upper.startswith('UNI'):
            continue
        hex_part = upper[3:]
        if not (4 <= len(hex_part) <= 6) or not all(c in '0123456789ABCDEF' for c in hex_part):
            continue
        try:
            target_cp = int(hex_part, 16)
        except ValueError:
            continue
        if target_cp == cp:
            continue   # 自映射，跳过
        target = chr(target_cp)
        # 只接受汉字、ASCII 可见字符、常用标点
        if '一' <= target <= '鿿' or '㐀' <= target <= '䶿' or target.isprintable():
            char_map[src] = target
    return char_map


def _decode_by_pixels(garbled_chars: set[str], font_bytes: bytes) -> dict[str, str]:
    """
    阶段2：多字体投票像素余弦相似度匹配。
    对每个乱码字，分别与各参考字体矩阵求余弦相似度，累加得分后取最高者。
    """
    from PIL import ImageFont
    import numpy as np

    _ensure_ref_matrix()
    custom_font = ImageFont.truetype(io.BytesIO(font_bytes), SIZE)
    n_chars = len(_ref_chars)

    char_map: dict[str, str] = {}
    for gc in garbled_chars:
        vec = _render_char(gc, custom_font)
        if vec.sum() < 5:   # 空白字形，跳过
            continue

        # 多字体累加得分：每个参考字体独立给出 (N,) 的相似度，求和后取最大
        total_scores = np.zeros(n_chars, dtype=np.float32)
        for mat in _ref_mats:
            total_scores += mat @ vec   # (N,)，已归一化，值域 [-1, 1]

        best_idx = int(total_scores.argmax())
        best_ch  = _ref_chars[best_idx]
        best_score = float(total_scores[best_idx])

        if best_ch != gc:
            char_map[gc] = best_ch
            log.info(f"[decrypt] pixel: {gc!r}(U+{ord(gc):04X}) → {best_ch!r} score={best_score:.3f}")

    return char_map


@app.post("/api/decrypt")
async def decrypt(req: DecryptRequest):
    log.info(f"[decrypt] texts={len(req.text)} b64_len={len(req.b64)}")
    try:
        from fontTools import ttLib

        # base64 解码（补充 padding）
        b64 = req.b64 + "=" * ((-len(req.b64)) % 4)
        font_bytes = base64.b64decode(b64)

        tt   = ttLib.TTFont(io.BytesIO(font_bytes))
        cmap = tt.getBestCmap() or {}

        # ── 阶段1：字形名解码 ────────────────────────────────────────────────
        char_map = _decode_by_glyph_name(cmap)
        log.info(f"[decrypt] stage1 glyph_name: {len(char_map)}/{len(cmap)} mapped")

        # ── 阶段2：对阶段1未能覆盖的乱码字做像素匹配 ───────────────────────
        cmap_chars = {chr(cp) for cp in cmap}
        remaining  = set()
        for t in req.text:
            for c in t:
                if c in cmap_chars and c not in char_map:
                    remaining.add(c)

        if remaining:
            pixel_map = _decode_by_pixels(remaining, font_bytes)
            log.info(f"[decrypt] stage2 pixel_match: {len(pixel_map)}/{len(remaining)} mapped")
            char_map.update(pixel_map)
        else:
            log.info("[decrypt] stage2 skipped (stage1 covered all)")

        # ── 应用映射 ─────────────────────────────────────────────────────────
        decrypted = ["".join(char_map.get(c, c) for c in t) for t in req.text]

        log.info(f"[decrypt] ok total_mapped={len(char_map)}")
        if decrypted:
            log.info(f"[decrypt] sample: {decrypted[0][:80]!r}")
        return {"text": decrypted}

    except Exception as ex:
        log.error(f"[decrypt] error: {ex}", exc_info=True)
        return {"text": req.text, "error": str(ex)}

# ── 健康检查 ──────────────────────────────────────────────────────────────────
@app.get("/")
async def health():
    return {"status": "ok", "version": "3.0"}
