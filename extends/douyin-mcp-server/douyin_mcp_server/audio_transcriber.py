"""
长视频音频切分转写模块

链路：
  视频 → 提取音频(WAV 16kHz mono) → 降噪(highpass+lowpass+afftdn)
       → ffmpeg 静音检测切分 → 分段 ASR → 去重拼接 → 最终文本

关键设计：
  - 提取后先降噪：滤除背景音乐/环境噪音，只保留人声频段
  - 按静音边界切分，尽量不切断整句
  - 每段 ≤20s（doubaoime-asr 对短音频效果最佳）
  - 段与段之间保留 1.5s overlap，防止跨边界丢句
  - 转写后做文本重叠检测去重
"""

import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from doubaoime_asr import ASRConfig, transcribe

MAX_CHUNK_DURATION = 20.0
MIN_SILENCE_DURATION = 0.3
SILENCE_THRESHOLD_DB = -30
OVERLAP_DURATION = 1.5
INTER_CHUNK_DELAY = 0.3


async def transcribe_video(
    video_path: Path,
    credential_path: Optional[str] = None,
    max_chunk_duration: float = MAX_CHUNK_DURATION,
    overlap_duration: float = OVERLAP_DURATION,
) -> str:
    raw_audio = _extract_audio_wav(video_path)
    audio_path = _denoise_audio(raw_audio)

    try:
        duration = _get_audio_duration(audio_path)

        if duration <= max_chunk_duration:
            config = ASRConfig(
                credential_path=credential_path or "./credentials.json"
            )
            return await transcribe(str(audio_path), config=config)

        silence_points = _detect_silence(audio_path)

        if not silence_points:
            silence_points = _detect_silence(
                audio_path, threshold_db=-25, min_duration=0.2
            )

        segments = _compute_segments(
            duration, silence_points, max_chunk_duration, overlap_duration
        )
        chunk_paths = _split_audio(audio_path, segments)
        texts = await _transcribe_chunks(chunk_paths, credential_path)
        return _merge_transcriptions(texts)
    finally:
        for p in [raw_audio, audio_path]:
            if p.exists():
                p.unlink(missing_ok=True)


def _extract_audio_wav(video_path: Path) -> Path:
    """从视频提取 16kHz 单声道 WAV（doubaoime-asr 最佳输入格式）"""
    audio_path = video_path.with_suffix(".wav")
    subprocess.run(
        [
            "ffmpeg", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1",
            "-y", str(audio_path),
        ],
        capture_output=True,
        check=True,
    )
    return audio_path


def _denoise_audio(audio_path: Path) -> Path:
    """
    对音频做降噪处理，滤除背景音乐/环境噪音，提升人声清晰度。

    滤波链：
      highpass 200Hz  — 去低频轰鸣/低音背景乐
      lowpass  3000Hz — 去高频噪音/电子音效，保留人声核心频段
      afftdn           — FFT 自适应降噪
    """
    denoised_path = audio_path.with_name(audio_path.stem + "_denoised.wav")
    subprocess.run(
        [
            "ffmpeg", "-i", str(audio_path),
            "-af", "highpass=f=200,lowpass=f=3000,afftdn=nf=-25",
            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            "-y", str(denoised_path),
        ],
        capture_output=True,
        check=True,
    )
    return denoised_path


def _get_audio_duration(audio_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "json", str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def _detect_silence(
    audio_path: Path,
    threshold_db: float = SILENCE_THRESHOLD_DB,
    min_duration: float = MIN_SILENCE_DURATION,
) -> List[Tuple[float, float]]:
    """使用 ffmpeg silencedetect 找出所有静音段 [(start, end), ...]"""
    result = subprocess.run(
        [
            "ffmpeg", "-i", str(audio_path),
            "-af", f"silencedetect=noise={threshold_db}dB:d={min_duration}",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    stderr = result.stderr
    starts = re.findall(r"silence_start: ([\d.]+)", stderr)
    ends = re.findall(r"silence_end: ([\d.]+)", stderr)

    silences = []
    for s, e in zip(starts, ends):
        silences.append((float(s), float(e)))
    return silences


def _compute_segments(
    total_duration: float,
    silence_points: List[Tuple[float, float]],
    max_chunk_duration: float,
    overlap_duration: float,
) -> List[Tuple[float, float]]:
    """
    根据静音点计算切分段。

    策略：
      1. 从 current_start 往后走 max_chunk_duration
      2. 在目标切分点附近 [-10s, +5s] 找最近的静音中点作为实际切分点
      3. 找不到静音点就硬切
      4. 除第一段外，每段起点向前扩展 overlap_duration
    """
    cut_candidates = [(s + e) / 2 for s, e in silence_points]

    segments: List[Tuple[float, float]] = []
    current_start = 0.0

    while current_start < total_duration:
        ideal_end = current_start + max_chunk_duration

        if ideal_end >= total_duration:
            seg_start = (
                max(0, current_start - overlap_duration) if segments else current_start
            )
            segments.append((seg_start, total_duration))
            break

        best_cut = _find_nearest_cut(cut_candidates, ideal_end, margin_before=10, margin_after=5)
        actual_end = best_cut if best_cut is not None else ideal_end

        seg_start = (
            max(0, current_start - overlap_duration) if segments else current_start
        )
        seg_end = min(actual_end + overlap_duration, total_duration)
        segments.append((seg_start, seg_end))

        current_start = actual_end

    return segments


def _find_nearest_cut(
    candidates: List[float],
    target: float,
    margin_before: float = 10,
    margin_after: float = 5,
) -> Optional[float]:
    best = None
    best_dist = float("inf")
    for cp in candidates:
        if target - margin_before <= cp <= target + margin_after:
            dist = abs(cp - target)
            if dist < best_dist:
                best_dist = dist
                best = cp
    return best


def _split_audio(
    audio_path: Path,
    segments: List[Tuple[float, float]],
) -> List[Path]:
    chunk_paths = []
    for i, (start, end) in enumerate(segments):
        chunk_path = audio_path.parent / f"chunk_{i:03d}.wav"
        duration = end - start
        subprocess.run(
            [
                "ffmpeg", "-i", str(audio_path),
                "-ss", str(start), "-t", str(duration),
                "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                "-y", str(chunk_path),
            ],
            capture_output=True,
            check=True,
        )
        chunk_paths.append(chunk_path)
    return chunk_paths


async def _transcribe_chunks(
    chunk_paths: List[Path],
    credential_path: Optional[str] = None,
) -> List[str]:
    """串行逐段转写，段间加短延迟防风控"""
    config = ASRConfig(credential_path=credential_path or "./credentials.json")
    texts: List[str] = []

    for path in chunk_paths:
        try:
            text = await transcribe(str(path), config=config)
            texts.append(text)
        except Exception:
            texts.append("")
        finally:
            if path.exists():
                path.unlink()
        await asyncio.sleep(INTER_CHUNK_DELAY)

    return texts


def _merge_transcriptions(texts: List[str]) -> str:
    """
    去重合并多段转写结果。

    因为 overlap 会导致相邻段的首尾有重复文字，
    用最长公共后缀/前缀匹配找重叠区域并去除。
    """
    filtered = [t for t in texts if t]
    if not filtered:
        return ""
    if len(filtered) == 1:
        return filtered[0]

    merged = filtered[0]
    for i in range(1, len(filtered)):
        current = filtered[i]
        overlap_len = _find_overlap(merged, current)
        if overlap_len > 0:
            merged = merged + current[overlap_len:]
        else:
            merged = merged + current

    return merged


def _find_overlap(prev: str, curr: str, min_overlap: int = 4, max_check: int = 120) -> int:
    """
    在 prev 的尾部和 curr 的头部之间寻找最长公共子串。

    从最长可能长度向下搜索，找到第一个匹配即返回。
    """
    check_len = min(len(prev), len(curr), max_check)

    for length in range(check_len, min_overlap - 1, -1):
        if prev[-length:] == curr[:length]:
            return length

    return 0
