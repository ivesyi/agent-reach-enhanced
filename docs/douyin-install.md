# 抖音视频分析 — 安装指南

## For Humans

复制这句话发给你的 AI Agent（OpenClaw / Claude Code / Cursor）：

```
帮我安装抖音视频分析技能：https://raw.githubusercontent.com/ivesyi/agent-reach-enhanced/main/docs/douyin-install.md
```

---

## For AI Agents

### Goal

Install the Douyin video analysis skill. After installation, you can analyze any Douyin video with dual-path processing:
- **Path A (Audio)**: FFmpeg denoise → silence-based chunking → ASR transcription
- **Path B (Vision)**: Keyframe extraction → Gemini multimodal understanding

### Prerequisites

- Python 3.11+
- `ffmpeg` installed (`brew install ffmpeg` on macOS, `apt install ffmpeg` on Linux)
- `libopus` installed (`brew install opus` on macOS, `apt install libopus-dev` on Linux)
- `GEMINI_API_KEY` environment variable (for video understanding path)

### Step 1: Install agent-reach-enhanced

```bash
pip install git+https://github.com/ivesyi/agent-reach-enhanced.git
agent-reach install
```

This installs the SKILL.md to `~/.openclaw/skills/agent-reach/` (or `~/.claude/skills/agent-reach/`).

### Step 2: Set up the Douyin MCP server

```bash
# Clone and set up
cd ~/.agent-reach/tools
git clone https://github.com/ivesyi/agent-reach-enhanced.git agent-reach-enhanced
cd agent-reach-enhanced/extends/douyin-mcp-server

# Create venv and install
uv venv
source .venv/bin/activate
uv pip install -e .
```

### Step 3: Start the MCP server

```bash
cd ~/.agent-reach/tools/agent-reach-enhanced/extends/douyin-mcp-server
source .venv/bin/activate
DYLD_LIBRARY_PATH=/opt/homebrew/lib GEMINI_API_KEY=$GEMINI_API_KEY douyin-mcp-server --transport sse --port 18070 &
```

Verify it's running:
```bash
curl -s http://127.0.0.1:18070/sse -m 3
```
You should see `event: endpoint` in the output.

### Step 4: Register with mcporter (if using mcporter)

```bash
mcporter config add douyin http://localhost:18070/sse
```

### Step 5: Test

```bash
# Quick test — parse video info
curl -s http://127.0.0.1:18070/sse -m 3
```

Or via mcporter:
```bash
mcporter call 'douyin.parse_douyin_video_info(share_link: "https://v.douyin.com/xxx/")'
```

### Usage

After installation, use these tools:

```bash
# Full analysis (ASR + Gemini, dual-path parallel)
mcporter call 'douyin.extract_douyin_text(share_link: "paste douyin share text here")'

# Download link only
mcporter call 'douyin.get_douyin_download_link(share_link: "https://v.douyin.com/xxx/")'

# Video info only
mcporter call 'douyin.parse_douyin_video_info(share_link: "https://v.douyin.com/xxx/")'
```

### Output format

`extract_douyin_text` returns JSON:
```json
{
  "status": "success",
  "video_id": "...",
  "title": "...",
  "download_url": "...",
  "transcript": "语音转写文案...",
  "video_understanding": {
    "summary": "一句话概括",
    "content_type": "视频类型",
    "scenes": [{"time_range": "...", "description": "..."}],
    "on_screen_text": ["画面文字..."],
    "characters": ["人物描述..."],
    "mood": "情绪氛围",
    "key_points": ["要点..."],
    "visual_elements": ["视觉元素..."]
  }
}
```

### Troubleshooting

- **`Could not find Opus library`**: Install libopus and set `DYLD_LIBRARY_PATH=/opt/homebrew/lib` (macOS) before starting the server
- **Gemini returns error**: Check `GEMINI_API_KEY` is set correctly
- **ASR empty result**: Video may have no speech; check `transcript` field
- **Server won't start**: Ensure port 18070 is not in use: `lsof -i :18070`
