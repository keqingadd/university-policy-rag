"""大模型调用：OpenAI 兼容 /chat/completions，或本地 Ollama 原生 /api/chat。

为什么有两套：
- OpenAI 兼容接口通用（DeepSeek / 通义 / 硅基流动 / Ollama 的 /v1 都行），但 Ollama 的
  /v1 兼容层不认识 "think" 参数，qwen3 这类混合推理模型会把几百个思考 token 也吐出来，
  端到端要 10~20 秒。
- Ollama 原生 /api/chat 支持 think=false，同一个问题从 ~15s 降到 ~0.3s（实测见
  reports/latency_compare.md），所以 localhost 场景自动走原生接口。

两个开关（都可选）：
  LLM_PROVIDER=ollama|openai   强制选接口；不填则按 base_url 里有没有 :11434 自动判断
  LLM_THINK=1                  打开思考链（默认关闭，演示/线上都要关）
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

_OFF = ("0", "false", "no", "off", "")


def base_url() -> str:
    return os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")


def model_name() -> str:
    return os.environ.get("LLM_MODEL", "deepseek-chat")


def is_ollama() -> bool:
    flag = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if flag in ("ollama", "native"):
        return True
    if flag in ("openai", "api", "compatible"):
        return False
    if os.environ.get("LLM_OLLAMA", "").strip() not in ("", "0"):
        return True
    return ":11434" in base_url()


def think_enabled() -> bool:
    return os.environ.get("LLM_THINK", "0").strip().lower() not in _OFF


def is_configured() -> bool:
    return bool(os.environ.get("LLM_API_KEY", "").strip()) or is_ollama()


def _ollama_root() -> str:
    root = base_url()
    if root.endswith("/v1"):
        root = root[:-3]
    return root.rstrip("/")


def _gen_ollama(messages: list[dict], temperature: float, max_tokens: int, timeout: int):
    body = json.dumps(
        {
            "model": model_name(),
            "messages": messages,
            "stream": True,
            "think": think_enabled(),
            # 让模型常驻显存：评测时首问不必等 10 秒冷启动重载
            "keep_alive": os.environ.get("LLM_KEEP_ALIVE", "30m"),
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        _ollama_root() + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                obj = json.loads(line)
                piece = (obj.get("message") or {}).get("content") or ""
                if piece:
                    yield piece
                if obj.get("done"):
                    break
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"Ollama 接口 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama 接口网络错误: {exc.reason}") from exc


def _gen_openai(messages: list[dict], temperature: float, max_tokens: int, timeout: int):
    key = os.environ.get("LLM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("未配置 LLM_API_KEY")
    body = json.dumps(
        {
            "model": model_name(),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url() + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload in ("", "[DONE]"):
                    if payload == "[DONE]":
                        break
                    continue
                obj = json.loads(payload)
                choices = obj.get("choices") or []
                if not choices:
                    continue
                piece = (choices[0].get("delta") or {}).get("content") or ""
                if piece:
                    yield piece
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"LLM 接口 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM 接口网络错误: {exc.reason}") from exc


def stream(messages: list[dict], temperature: float = 0.2, max_tokens: int = 500, timeout: int = 90):
    """逐段吐出生成的文本（首个 token 立刻可用，UI 可以先渲染出来）。"""
    gen = _gen_ollama if is_ollama() else _gen_openai
    yield from gen(messages, temperature, max_tokens, timeout)


def chat(messages: list[dict], temperature: float = 0.2, max_tokens: int = 500, timeout: int = 90) -> str:
    return "".join(stream(messages, temperature, max_tokens, timeout)).strip()
