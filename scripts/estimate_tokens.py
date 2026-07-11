# -*- coding: utf-8 -*-
"""scripts/estimate_tokens.py - 估算 DeepSeek token 用量与费用，状态栏风格输出。

参考:
  https://api-docs.deepseek.com/zh-cn/quick_start/token_usage
  https://api-docs.deepseek.com/zh-cn/quick_start/pricing
  https://mp.weixin.qq.com/s/C7muCdyaKWkVco7OJVGBDg

用法:
  echo "文本" | python scripts/estimate_tokens.py
  echo "文本" | python scripts/estimate_tokens.py --status --context-used 3456 --context-total 10000
  python scripts/estimate_tokens.py --balance        # 查询 DeepSeek 余额
"""

import sys, os, io, json, argparse

# ── Windows GBK 兼容 ──────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── DeepSeek 模型定价（元 / 百万 tokens） ──────────────────────
MODEL_PRICING = {
    "deepseek-v4-flash": {
        "input_cache_hit": 0.02, "input_cache_miss": 1.0, "output": 2.0,
        "display_name": "DS V4 Flash",
    },
    "deepseek-v4-pro": {
        "input_cache_hit": 0.025, "input_cache_miss": 3.0, "output": 6.0,
        "display_name": "DS V4 Pro",
    },
}

DEFAULT_MODEL = "deepseek-v4-flash"

# ── DeepSeek 余额 API ─────────────────────────────────────────
DEEPSEEK_BALANCE_URL = "https://api.deepseek.com/user/balance"

# ═══════════════════════════════════════════════════════════════
# 核心函数
# ═══════════════════════════════════════════════════════════════

def estimate_tokens(text: str) -> int:
    """估算 token 数量（DeepSeek 官方换算）。"""
    if not text:
        return 0
    cjk = alpha = digit = space = other = 0
    for ch in text:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x20000 <= cp <= 0x2A6DF):
            cjk += 1
        elif ch.isdigit():
            digit += 1
        elif ch.isalpha():
            alpha += 1
        elif ch in (" ", "\t", "\n", "\r"):
            space += 1
        else:
            other += 1
    tokens = cjk * 0.6 + alpha * 0.3 + digit * 0.3 + space * 0.3 + other * 0.3
    return max(1, int(tokens + 0.5))


def format_token(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def format_rmb(rmb: float) -> str:
    if rmb < 0.00001:
        return "~0"
    if rmb < 0.001:
        return f"{rmb * 100:.4f}分"
    if rmb < 1:
        return f"{rmb * 100:.2f}分"
    return f"{rmb:.4f}元"


def calculate_cost(tokens: int, model: str = DEFAULT_MODEL) -> dict:
    """估算费用。输入/输出 70%/30%，缓存命中率 60%。"""
    prices = MODEL_PRICING.get(model, {}).copy()
    if not prices:
        return {}
    input_tokens = int(tokens * 0.7)
    output_tokens = tokens - input_tokens
    cache_hit = int(input_tokens * 0.6)
    cache_miss = input_tokens - cache_hit
    cost_hit = cache_hit * prices.pop("input_cache_hit", 0) / 1_000_000
    cost_miss = cache_miss * prices.pop("input_cache_miss", 0) / 1_000_000
    cost_out = output_tokens * prices.pop("output", 0) / 1_000_000
    return {
        "total_tokens": tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_hit": cache_hit,
        "cache_miss": cache_miss,
        "cost_cache_hit": cost_hit,
        "cost_cache_miss": cost_miss,
        "cost_output": cost_out,
        "total_cost_rmb": cost_hit + cost_miss + cost_out,
        **prices,  # display_name 等
    }


# ═══════════════════════════════════════════════════════════════
# 格式输出
# ═══════════════════════════════════════════════════════════════

STATUS_BAR_FILL  = "\u2588"  # █
STATUS_BAR_EMPTY = "\u2591"  # ░


def format_status_line(cost_info: dict, ctx_used: int = 0, ctx_total: int = 0) -> str:
    """类似 Claude Code statusLine 风格的单行状态栏。"""
    parts = []
    parts.append(f"[{cost_info.get('display_name', '?')}]")

    if ctx_total > 0:
        pct = round(ctx_used / ctx_total * 100)
        bar_len = 8
        filled = round(bar_len * pct / 100)
        bar = STATUS_BAR_FILL * filled + STATUS_BAR_EMPTY * (bar_len - filled)
        parts.append(f"[{bar}] {format_token(ctx_used)}/{format_token(ctx_total)} ({pct}%)")

    total = cost_info.get("total_cost_rmb", 0)
    if total >= 0.00001:
        parts.append(f"[{format_rmb(total)}]")

    hit = cost_info.get("cache_hit", 0)
    inp = cost_info.get("input_tokens", 1)
    parts.append(f"[cache {round(hit / inp * 100)}% hit]")

    return "  ".join(parts)


# ═══════════════════════════════════════════════════════════════
# DeepSeek 余额查询
# ═══════════════════════════════════════════════════════════════

def fetch_balance(api_key: str | None = None) -> dict:
    """调用 DeepSeek /user/balance 接口获取余额。"""
    import urllib.request
    key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return {"error": "需要设置 DEEPSEEK_API_KEY 环境变量"}
    req = urllib.request.Request(
        DEEPSEEK_BALANCE_URL,
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=10)
        data = json.loads(resp.read().decode("utf-8"))
        return data
    except Exception as e:
        return {"error": str(e)}


def format_balance(balance_data: dict) -> str:
    """格式化余额信息。"""
    if "error" in balance_data:
        return f"[余额查询失败] {balance_data['error']}"
    infos = balance_data.get("balance_infos", [])
    if not infos:
        return "[无余额信息]"
    lines = []
    for info in infos:
        currency = info.get("currency", "?")
        total = info.get("total_balance", "0")
        granted = info.get("granted_balance", "0")
        topped = info.get("topped_up_balance", "0")
        available = "\u2714 \u6709\u6548" if balance_data.get("is_available") else "\u2718 \u65e0\u6548"
        lines.append(f"[{currency}] \u603b\u4f59\u989d: {total}  |  \u8d60\u9001: {granted}  |  \u5145\u503c: {topped}  |  {available}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="DeepSeek Token \u7528\u91cf\u4e0e\u8d39\u7528\u4f30\u7b97")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODEL_PRICING.keys()))
    parser.add_argument("--status", action="store_true", help="\u4ec5\u8f93\u51fa\u72b6\u6001\u680f\u683c\u5f0f")
    parser.add_argument("--context-used", type=int, default=0, help="\u5df2\u7528\u4e0a\u4e0b\u6587")
    parser.add_argument("--context-total", type=int, default=0, help="\u603b\u4e0a\u4e0b\u6587")
    parser.add_argument("--balance", action="store_true", help="\u67e5\u8be2 DeepSeek \u4f59\u989d")
    args = parser.parse_args()

    # 余额查询模式
    if args.balance:
        data = fetch_balance()
        print(format_balance(data))
        return

    # Token 估算模式
    text = sys.stdin.read()
    count = estimate_tokens(text)
    cost_info = calculate_cost(count, model=args.model)

    if args.status:
        print(format_status_line(cost_info, args.context_used, args.context_total))
    elif not sys.stdin.isatty():
        print(count)
        print(file=sys.stderr)
        print(f"\u2550" * 40, file=sys.stderr)
        print(f"  Token: {format_token(count)}  ", file=sys.stderr)
        print(f"  \u8d39\u7528: {format_rmb(cost_info['total_cost_rmb'])} ({cost_info['display_name']})", file=sys.stderr)
        print(f"  \u8f93\u5165 ~{format_token(cost_info['input_tokens'])} / \u8f93\u51fa ~{format_token(cost_info['output_tokens'])}", file=sys.stderr)
        print(f"  \u7f13\u5b58: \u547d\u4e2d {cost_info['cache_hit']} + \u672a\u547d\u4e2d {cost_info['cache_miss']}", file=sys.stderr)
        print(f"\u2550" * 40, file=sys.stderr)
    else:
        print(f"Token: {format_token(count)}  |  \u8d39\u7528: {format_rmb(cost_info['total_cost_rmb'])} ({cost_info['display_name']})")


if __name__ == "__main__":
    main()
