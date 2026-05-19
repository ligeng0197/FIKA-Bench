#!/usr/bin/env python3
"""
Reverse Image Search — find image source and visually similar images.
Usage: search.py <image_url_or_path> [engine] [limit]
Engines: baidu (default), tineye, all
"""
import sys
import json
import asyncio
from pathlib import Path


def _maybe_add_import_root(candidate: Path) -> None:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))


SCRIPT_PATH = Path(__file__).resolve()

# Sibling virtualenv site-packages, if present.
venv = SCRIPT_PATH.parent / ".venv"
if venv.exists():
    lib_dir = venv / "lib"
    if lib_dir.exists():
        for child in lib_dir.iterdir():
            site_packages = child / "site-packages"
            if site_packages.exists():
                _maybe_add_import_root(site_packages)
                break

# Repo-local dependency cache used by this project.
for parent in SCRIPT_PATH.parents:
    deps_dir = parent / ".deps"
    if deps_dir.exists():
        _maybe_add_import_root(deps_dir)
        break

from PicImageSearch import BaiDu, Tineye  # noqa: E402


ENGINES = {"baidu": BaiDu, "tineye": Tineye}


def is_local_file(path: str) -> bool:
    if path.startswith(("http://", "https://", "ftp://")):
        return False
    return Path(path).exists()


def trim(value, max_len: int = 300):
    if isinstance(value, str):
        return value.replace("\n", " ").strip()[:max_len]
    if isinstance(value, (list, tuple)):
        return [trim(item, max_len=max_len) for item in value]
    return value


def item_to_dict(item, engine_name: str) -> dict:
    fields = [
        "title",
        "name",
        "text",
        "url",
        "thumbnail",
        "image_url",
        "domain",
        "source",
        "content",
        "description",
        "short_description",
        "crawl_date",
        "size",
    ]
    row = {"source_engine": engine_name}
    for field in fields:
        if hasattr(item, field):
            value = getattr(item, field)
            if value:
                row[field] = trim(value)
    return row if row.get("url") or row.get("image_url") else {}


def parse_results(resp, engine_name: str, limit: int) -> list[dict]:
    candidates = []
    for attr in ("exact_matches", "raw", "visual_search", "pages_including"):
        value = getattr(resp, attr, None)
        if isinstance(value, list):
            for item in value:
                parsed = item_to_dict(item, engine_name)
                if parsed:
                    candidates.append(parsed)

    deduped = []
    seen = set()
    for item in candidates:
        key = item.get("url") or item.get("image_url")
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


async def search_engine(cls, input_path: str, name: str, limit: int) -> dict:
    try:
        engine = cls()
        if is_local_file(input_path):
            resp = await engine.search(file=input_path)
        else:
            resp = await engine.search(url=input_path)
        results = parse_results(resp, name, limit)
        return {
            "engine": name,
            "count": len(results),
            "results": results,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "engine": name,
            "count": 0,
            "error": str(exc),
            "results": [],
        }


async def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: search.py <image_url_or_path> [engine] [limit]"}))
        sys.exit(1)

    input_path = sys.argv[1]
    engine = sys.argv[2] if len(sys.argv) > 2 else "baidu"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    local = is_local_file(input_path)

    if engine == "all":
        outputs = []
        total_found = 0
        for name, cls in ENGINES.items():
            result = await search_engine(cls, input_path, name, limit)
            outputs.append(result)
            total_found += result.get("count", 0)
        output = {
            "status": 200,
            "query": input_path,
            "is_local_file": local,
            "engine": "all",
            "total_found": total_found,
            "engines": outputs,
        }
    elif engine in ENGINES:
        result = await search_engine(ENGINES[engine], input_path, engine, limit)
        output = {
            "status": 200,
            "query": input_path,
            "is_local_file": local,
            "engine": engine,
            "total_found": result.get("count", 0),
            "results": result.get("results", []),
        }
        if result.get("error"):
            output["error"] = result["error"]
    else:
        output = {"error": f"Unknown engine: {engine}. Available: {', '.join(ENGINES)}, all"}

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
