#!/usr/bin/env python3
"""
抖音无水印视频下载并提取文本的 MCP 服务器

双路并行链路：
  路径A（听觉）: 视频 → 提取音频 → 降噪 → 静音切分 → doubaoime-asr → 语音文案
  路径B（视觉）: 视频 → Gemini 多模态理解 → 画面/场景/字幕/剧情
  合并输出 JSON → 交给调用方 agent 处理
"""

import asyncio
import os
import re
import json
import requests
import tempfile
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp import Context

from .audio_transcriber import transcribe_video
from .video_understanding import understand_video


mcp = FastMCP("Douyin MCP Server",
              dependencies=["requests", "doubaoime-asr"])

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) EdgiOS/121.0.2277.107 Version/17.0 Mobile/15E148 Safari/604.1'
}

DEFAULT_CREDENTIAL_PATH = os.path.expanduser("~/.agent-reach/doubao-asr-credentials.json")


class DouyinProcessor:
    """抖音视频处理器"""

    def __init__(self, credential_path: Optional[str] = None):
        self.credential_path = credential_path or DEFAULT_CREDENTIAL_PATH
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def __del__(self):
        """清理临时目录"""
        import shutil
        if hasattr(self, 'temp_dir') and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def parse_share_url(self, share_text: str) -> dict:
        """从分享文本中提取无水印视频链接"""
        # 提取分享链接
        urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', share_text)
        if not urls:
            raise ValueError("未找到有效的分享链接")
        
        share_url = urls[0]
        share_response = requests.get(share_url, headers=HEADERS)
        video_id = share_response.url.split("?")[0].strip("/").split("/")[-1]
        share_url = f'https://www.iesdouyin.com/share/video/{video_id}'
        
        # 获取视频页面内容
        response = requests.get(share_url, headers=HEADERS)
        response.raise_for_status()
        
        pattern = re.compile(
            pattern=r"window\._ROUTER_DATA\s*=\s*(.*?)</script>",
            flags=re.DOTALL,
        )
        find_res = pattern.search(response.text)

        if not find_res or not find_res.group(1):
            raise ValueError("从HTML中解析视频信息失败")

        # 解析JSON数据
        json_data = json.loads(find_res.group(1).strip())
        VIDEO_ID_PAGE_KEY = "video_(id)/page"
        NOTE_ID_PAGE_KEY = "note_(id)/page"
        
        if VIDEO_ID_PAGE_KEY in json_data["loaderData"]:
            original_video_info = json_data["loaderData"][VIDEO_ID_PAGE_KEY]["videoInfoRes"]
        elif NOTE_ID_PAGE_KEY in json_data["loaderData"]:
            original_video_info = json_data["loaderData"][NOTE_ID_PAGE_KEY]["videoInfoRes"]
        else:
            raise Exception("无法从JSON中解析视频或图集信息")

        data = original_video_info["item_list"][0]

        # 获取视频信息
        video_url = data["video"]["play_addr"]["url_list"][0].replace("playwm", "play")
        desc = data.get("desc", "").strip() or f"douyin_{video_id}"
        
        # 替换文件名中的非法字符
        desc = re.sub(r'[\\/:*?"<>|]', '_', desc)
        
        return {
            "url": video_url,
            "title": desc,
            "video_id": video_id
        }
    
    async def download_video(self, video_info: dict, ctx: Context) -> Path:
        """异步下载视频到临时目录"""
        filename = f"{video_info['video_id']}.mp4"
        filepath = self.temp_dir / filename
        
        ctx.info(f"正在下载视频: {video_info['title']}")
        
        response = requests.get(video_info['url'], headers=HEADERS, stream=True)
        response.raise_for_status()
        
        # 获取文件大小
        total_size = int(response.headers.get('content-length', 0))
        
        # 异步下载文件，显示进度
        with open(filepath, 'wb') as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = downloaded / total_size
                        await ctx.report_progress(downloaded, total_size)
        
        ctx.info(f"视频下载完成: {filepath}")
        return filepath
    
    async def extract_text_from_video(self, video_path: Path) -> str:
        """
        从本地视频文件提取文案（doubaoime-asr，免费）

        长视频会自动进行：静音切分 → 分段转写 → 去重拼接
        """
        return await transcribe_video(
            video_path,
            credential_path=self.credential_path,
        )
    
    def cleanup_files(self, *file_paths: Path):
        """清理指定的文件"""
        for file_path in file_paths:
            if file_path.exists():
                file_path.unlink()


@mcp.tool()
def get_douyin_download_link(share_link: str) -> str:
    """
    获取抖音视频的无水印下载链接

    参数:
    - share_link: 抖音分享链接或包含链接的文本

    返回:
    - 包含下载链接和视频信息的JSON字符串
    """
    try:
        processor = DouyinProcessor()
        video_info = processor.parse_share_url(share_link)

        return json.dumps({
            "status": "success",
            "video_id": video_info["video_id"],
            "title": video_info["title"],
            "download_url": video_info["url"],
            "description": f"视频标题: {video_info['title']}",
            "usage_tip": "可以直接使用此链接下载无水印视频"
        }, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error": f"获取下载链接失败: {str(e)}"
        }, ensure_ascii=False, indent=2)


@mcp.tool()
async def extract_douyin_text(
    share_link: str,
    ctx: Context = None,
) -> str:
    """
    从抖音分享链接全面解析视频内容（双路并行）

    路径A（听觉）: 音频降噪 → 静音切分 → doubaoime-asr 分段转写 → 语音文案
    路径B（视觉）: Gemini 多模态理解 → 画面/场景/字幕/剧情

    无需 ASR 的 API Key（doubaoime-asr 免费）。
    Gemini 视频理解需要配置 GEMINI_API_KEY 环境变量。

    参数:
    - share_link: 抖音分享链接或包含链接的文本

    返回:
    - JSON 字符串，包含 transcript（语音文案）和 video_understanding（视频理解）
    """
    try:
        credential_path = os.getenv("DOUBAO_ASR_CREDENTIAL_PATH", DEFAULT_CREDENTIAL_PATH)
        processor = DouyinProcessor(credential_path)

        ctx.info("正在解析抖音分享链接...")
        video_info = processor.parse_share_url(share_link)

        ctx.info(f"正在下载视频: {video_info['title']}...")
        video_path = await processor.download_video(video_info, ctx)

        try:
            ctx.info("双路并行处理：路径A(ASR语音转写) + 路径B(Gemini视频理解)...")

            asr_task = asyncio.create_task(
                processor.extract_text_from_video(video_path)
            )

            loop = asyncio.get_event_loop()
            gemini_task = loop.run_in_executor(
                None, _run_gemini_understanding, video_path
            )

            transcript, vision_result = await asyncio.gather(
                asr_task, gemini_task, return_exceptions=True
            )

            if isinstance(transcript, Exception):
                ctx.error(f"ASR 转写出错: {transcript}")
                transcript = ""
            if isinstance(vision_result, Exception):
                ctx.error(f"Gemini 视频理解出错: {vision_result}")
                vision_result = {"error": str(vision_result)}

            ctx.info("双路处理完成!")

            result = {
                "status": "success",
                "video_id": video_info["video_id"],
                "title": video_info["title"],
                "download_url": video_info["url"],
                "transcript": transcript,
                "video_understanding": vision_result,
            }
            return json.dumps(result, ensure_ascii=False, indent=2)

        finally:
            processor.cleanup_files(video_path)

    except Exception as e:
        ctx.error(f"处理过程中出现错误: {str(e)}")
        return json.dumps({
            "status": "error",
            "error": f"提取抖音视频内容失败: {str(e)}"
        }, ensure_ascii=False, indent=2)


def _run_gemini_understanding(video_path: Path) -> dict:
    """在线程池中运行 Gemini 视频理解（同步 HTTP 调用）"""
    return understand_video(video_path)


@mcp.tool()
def parse_douyin_video_info(share_link: str) -> str:
    """
    解析抖音分享链接，获取视频基本信息

    参数:
    - share_link: 抖音分享链接或包含链接的文本

    返回:
    - 视频信息（JSON格式字符串）
    """
    try:
        processor = DouyinProcessor()
        video_info = processor.parse_share_url(share_link)

        return json.dumps({
            "video_id": video_info["video_id"],
            "title": video_info["title"],
            "download_url": video_info["url"],
            "status": "success"
        }, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error": str(e)
        }, ensure_ascii=False, indent=2)


@mcp.resource("douyin://video/{video_id}")
def get_video_info(video_id: str) -> str:
    """
    获取指定视频ID的详细信息

    参数:
    - video_id: 抖音视频ID

    返回:
    - 视频详细信息
    """
    share_url = f"https://www.iesdouyin.com/share/video/{video_id}"
    try:
        processor = DouyinProcessor()
        video_info = processor.parse_share_url(share_url)
        return json.dumps(video_info, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"获取视频信息失败: {str(e)}"


@mcp.prompt()
def douyin_text_extraction_guide() -> str:
    """抖音视频内容解析使用指南"""
    return """
# 抖音视频内容解析使用指南

## 功能说明
从抖音分享链接中全面解析视频内容，双路并行：

- **路径A（听觉）**: 音频降噪 → 静音切分 → doubaoime-asr 分段转写 → 语音文案
- **路径B（视觉）**: Gemini 多模态理解 → 画面/场景/字幕OCR/剧情/情绪

输出 JSON 格式，包含 `transcript` 和 `video_understanding` 两部分。

## 工具说明
- `extract_douyin_text`: 双路并行解析（ASR + Gemini），输出完整 JSON
- `get_douyin_download_link`: 获取无水印视频下载链接
- `parse_douyin_video_info`: 仅解析视频基本信息

## 环境变量
- `GEMINI_API_KEY`: Gemini API Key（视频理解必需）
- `GEMINI_API_BASE`: Gemini API 地址（可选，有默认值）
- `GEMINI_MODEL`: Gemini 模型（可选，默认 gemini-2.5-flash-preview-05-20）
- `DOUBAO_ASR_CREDENTIAL_PATH`: ASR 凭据路径（可选，默认 ~/.agent-reach/doubao-asr-credentials.json）

## 系统要求
- ffmpeg（音频提取/降噪/切分）
- libopus（doubaoime-asr 依赖）

## 输出格式
```json
{
  "status": "success",
  "video_id": "...",
  "title": "...",
  "download_url": "...",
  "transcript": "完整语音文案...",
  "video_understanding": {
    "summary": "一句话概括",
    "content_type": "视频类型",
    "scenes": [...],
    "on_screen_text": [...],
    "characters": [...],
    "mood": "...",
    "key_points": [...],
    "visual_elements": [...]
  }
}
```
"""


def main():
    """启动MCP服务器，支持 stdio / SSE 两种传输模式"""
    import argparse

    parser = argparse.ArgumentParser(description="Douyin MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="传输模式: stdio (默认, 供 Claude Code 等直接集成) 或 sse (HTTP, 供 mcporter/OpenClaw 调用)",
    )
    parser.add_argument(
        "--port", type=int, default=18070,
        help="SSE 模式监听端口 (默认 18070)",
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1",
        help="SSE 模式监听地址 (默认 127.0.0.1)",
    )
    args = parser.parse_args()

    if args.transport == "sse":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()