"""
Gemini 视频理解模块

通过关键帧截图 + Gemini 多模态分析，获取视频的视觉维度内容：
  - 画面中的叠加文字 / 字幕 OCR
  - 场景描述、人物、动作
  - 剧情/逻辑梳理
  - 情绪、氛围、表演风格
  - 关键信息提取

采用关键帧截图方案（而非整视频上传），确保轻量、快速、兼容各种 API 代理。
"""

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import List, Optional

import requests

DEFAULT_API_BASE = "https://gemini-balance-qdqy.onrender.com"
DEFAULT_MODEL = "gemini-2.5-flash"

KEYFRAME_INTERVAL = 5
MAX_KEYFRAMES = 20

SYSTEM_PROMPT = """\
你是一个视频内容分析专家。下面是从一个视频中每隔几秒截取的关键帧图片（按时间顺序排列）。
请根据这些关键帧分析视频内容，以 JSON 格式输出：

{
  "summary": "一句话概括视频内容",
  "content_type": "视频类型（如：喜剧/教程/vlog/评测/新闻等）",
  "scenes": [
    {
      "time_range": "大致时间范围（如 0:00-0:30）",
      "description": "这个场景发生了什么"
    }
  ],
  "on_screen_text": ["画面中出现的所有叠加文字/字幕/标题卡"],
  "characters": ["出现的人物及其特征"],
  "mood": "整体情绪/氛围",
  "key_points": ["视频的核心要点/亮点"],
  "visual_elements": ["画面中重要的视觉元素（道具、场景、特效等）"]
}

要求：
1. 按时间顺序阅读每一张关键帧
2. 不要遗漏画面中出现的文字（包括字幕、标题、水印）
3. 根据帧之间的变化推断动作和剧情发展
4. 描述要具体、准确
5. 只输出 JSON，不要其他文字\
"""


def understand_video(
    video_path: Path,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """
    通过关键帧截图 + Gemini 分析视频内容。

    流程：ffmpeg 每 N 秒截一帧 → base64 编码 → 作为多图发给 Gemini → 返回结构化分析
    """
    key = api_key or os.getenv("GEMINI_API_KEY", "")
    base = api_base or os.getenv("GEMINI_API_BASE", DEFAULT_API_BASE)
    mdl = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    if not key:
        return {"error": "未配置 GEMINI_API_KEY"}

    frames = _extract_keyframes(video_path)
    if not frames:
        return {"error": "未能从视频提取关键帧"}

    try:
        content_parts = [{"type": "text", "text": SYSTEM_PROMPT}]

        for i, frame_path in enumerate(frames):
            frame_bytes = frame_path.read_bytes()
            b64 = base64.b64encode(frame_bytes).decode("utf-8")
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        url = f"{base.rstrip('/')}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": mdl,
            "messages": [{"role": "user", "content": content_parts}],
            "max_tokens": 8192,
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        raw_text = data["choices"][0]["message"]["content"]
        return _parse_json_response(raw_text)

    finally:
        for f in frames:
            f.unlink(missing_ok=True)


def _extract_keyframes(
    video_path: Path,
    interval: int = KEYFRAME_INTERVAL,
    max_frames: int = MAX_KEYFRAMES,
) -> List[Path]:
    """用 ffmpeg 每隔 interval 秒截取一帧 JPEG，最多 max_frames 张。"""
    output_dir = video_path.parent
    pattern = output_dir / "keyframe_%03d.jpg"

    subprocess.run(
        [
            "ffmpeg", "-i", str(video_path),
            "-vf", f"fps=1/{interval},scale=640:-2",
            "-q:v", "5",
            "-frames:v", str(max_frames),
            "-y", str(pattern),
        ],
        capture_output=True,
        check=True,
    )

    frames = sorted(output_dir.glob("keyframe_*.jpg"))
    return frames[:max_frames]


def _parse_json_response(text: str) -> dict:
    """从 LLM 响应中提取 JSON，兼容被 markdown 代码块包裹的情况。"""
    import re

    json_match = re.search(r"```(?:json)?\s*\n(.*?)\n\s*```", text, re.DOTALL)
    if json_match:
        cleaned = json_match.group(1).strip()
    else:
        cleaned = text.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"raw_response": text}
