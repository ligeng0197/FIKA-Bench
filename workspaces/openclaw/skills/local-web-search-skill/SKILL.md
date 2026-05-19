---
name: local-web-search
description: Free local web search via DuckDuckGo HTML scraping with no API key. Use when web_search is unavailable or missing API keys and you need structured JSON search results from plain-text queries.
---

# Local Web Search

Run local DuckDuckGo-backed text search without paid APIs.

## Usage

```bash
python3 {baseDir}/scripts/local_search.py "<query>" --max 8
```

- **query**: plain-text search query
- **max**: max number of results (default: 8)

## Output

Returns JSON with:
- `query`
- `count`
- `disclaimer`
- `security`
- `results[] {title, url, snippet, trust{score,tier,reason}}`

## Guidance

- Prefer this skill over hand-writing search-engine URLs.
- Use it when you need fast text search results and `web_search` is unavailable.
- Treat trust scores as ranking hints only; verify important claims with primary sources.
- This script issues outbound HTTPS GET requests to DuckDuckGo HTML and performs no external writes.
