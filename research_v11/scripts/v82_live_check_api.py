#!/usr/bin/env python
"""v82-Live: non-billed API endpoint/model availability check (never prints the key)."""
from __future__ import annotations
import json
from pathlib import Path
import urllib.request

ENV = Path(r"D:\LLM_MAPPO-main\.env")
BASE = "https://maas.qianwenaiapi.com/compatible-mode/v1"


def load_key() -> str:
    for line in ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("LLM_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("LLM_API_KEY not found in .env")


def main() -> int:
    key = load_key()
    print("key_loaded", bool(key), "len", len(key))
    req = urllib.request.Request(BASE + "/models", headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode())
        ids = [m.get("id") for m in data.get("data", [])]
        print("n_models", len(ids))
        print("has_pinned", "qwen-flash-2025-07-28" in ids)
        print("qwen_models", [x for x in ids if x and "qwen" in x.lower()][:30])
        for m in data.get("data", []):
            if m.get("id") == "qwen-flash-2025-07-28":
                print("pinned_meta", json.dumps(m, ensure_ascii=False)[:1000])
    except Exception as e:
        body = ""
        if hasattr(e, "read"):
            try:
                body = e.read().decode("utf-8", "ignore")[:500]
            except Exception:
                pass
        print("models_error", type(e).__name__, str(e)[:300], body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())