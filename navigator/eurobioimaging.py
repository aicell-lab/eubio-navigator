"""
Euro-BioImaging data loader and search tools.

Downloads the pre-built combined index from aicell-lab GitHub Pages,
loads BM25 for full-text search, and exposes tool functions for the
ReAct agent.
"""
from __future__ import annotations

import asyncio
import json
import logging
import pickle
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import bm25s
import httpx

logger = logging.getLogger(__name__)

_BASE_URL = "https://aicell-lab.github.io/euro-bioimaging-finder"
_INDEX_URL = f"{_BASE_URL}/eurobioimaging_index.json"
_BM25_URL = f"{_BASE_URL}/eurobioimaging_bm25_index.pkl"

# Local data directory (populated by cloning euro-bioimaging-finder build output)
_LOCAL_DATA_DIR = Path(__file__).parent.parent / "data"
_LOCAL_INDEX = _LOCAL_DATA_DIR / "eurobioimaging_index.json"
_LOCAL_BM25 = _LOCAL_DATA_DIR / "eurobioimaging_bm25_index.pkl"

# In-memory data store
_tech_data: List[Dict[str, Any]] = []
_nodes_data: List[Dict[str, Any]] = []
_website_data: List[Dict[str, Any]] = []
_bm25_retriever: Optional[Any] = None
_bm25_metadata: Optional[List[Dict]] = None
_loaded = False
_load_lock = asyncio.Lock()


async def ensure_loaded() -> None:
    """Load data from local files or download from remote (thread-safe)."""
    global _loaded, _tech_data, _nodes_data, _website_data, _bm25_retriever, _bm25_metadata
    if _loaded:
        return
    async with _load_lock:
        if _loaded:
            return

        if _LOCAL_INDEX.exists():
            # ── Load from bundled local files ──
            logger.info("Loading Euro-BioImaging index from local file %s", _LOCAL_INDEX)
            with open(_LOCAL_INDEX, "r", encoding="utf-8") as f:
                data = json.load(f)

            _tech_data = data.get("technologies", [])
            _nodes_data = data.get("nodes", [])
            _website_data = data.get("website_pages", [])
            _bm25_metadata = data.get("bm25_metadata", [])

            if _LOCAL_BM25.exists():
                try:
                    with open(_LOCAL_BM25, "rb") as f:
                        _bm25_retriever = pickle.load(f)
                    logger.info("BM25 index loaded from local file (%d documents)", len(_bm25_metadata or []))
                except Exception as exc:
                    logger.warning("Could not load local BM25 index, using keyword fallback: %s", exc)
                    _bm25_retriever = None
        else:
            # ── Download from remote ──
            logger.info("Local index not found, downloading from %s …", _INDEX_URL)
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.get(_INDEX_URL)
                resp.raise_for_status()
                data = resp.json()

                _tech_data = data.get("technologies", [])
                _nodes_data = data.get("nodes", [])
                _website_data = data.get("website_pages", [])
                _bm25_metadata = data.get("bm25_metadata", [])

                try:
                    bm25_resp = await client.get(_BM25_URL)
                    bm25_resp.raise_for_status()
                    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
                        tmp.write(bm25_resp.content)
                        tmp.flush()
                        with open(tmp.name, "rb") as f:
                            _bm25_retriever = pickle.load(f)
                    logger.info("BM25 index downloaded (%d documents)", len(_bm25_metadata or []))
                except Exception as exc:
                    logger.warning("Could not download BM25 index, using keyword fallback: %s", exc)
                    _bm25_retriever = None

        logger.info(
            "Loaded %d technologies, %d nodes, %d website pages",
            len(_tech_data), len(_nodes_data), len(_website_data),
        )
        _loaded = True


# ---------------------------------------------------------------------------
# Tool functions (called by the ReAct agent)
# ---------------------------------------------------------------------------

async def fulltext_search(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    BM25 full-text search across technologies, nodes, and website pages.
    Falls back to keyword matching if BM25 is unavailable.
    """
    await ensure_loaded()

    if _bm25_retriever and _bm25_metadata:
        return _bm25_search(query, k)
    return _keyword_search(query, k)


def _bm25_search(query: str, k: int) -> List[Dict[str, Any]]:
    query_tokens = bm25s.tokenize(query)
    results, scores = _bm25_retriever.retrieve(query_tokens, k=k)
    out: List[Dict[str, Any]] = []
    for i in range(results.shape[1]):
        doc_idx = results[0, i]
        score = float(scores[0, i])
        meta = _bm25_metadata[doc_idx]
        doc_type = meta["type"]
        doc_id = meta["id"]

        if doc_type == "tech":
            item = _tech_by_id(doc_id)
            if item:
                out.append({
                    "type": "technology",
                    "id": doc_id,
                    "name": item.get("name", ""),
                    "description": item.get("description", "")[:400],
                    "category": item.get("category", {}),
                    "provider_node_ids": item.get("provider_node_ids", []),
                    "score": score,
                })
        elif doc_type == "node":
            item = _node_by_id(doc_id)
            if item:
                out.append({
                    "type": "node",
                    "id": doc_id,
                    "name": item.get("name", ""),
                    "description": item.get("description", "")[:400],
                    "country": item.get("country", {}),
                    "offer_technology_ids": item.get("offer_technology_ids", []),
                    "score": score,
                })
        elif doc_type == "page":
            item = _page_by_id(doc_id)
            if item:
                out.append({
                    "type": "page",
                    "id": doc_id,
                    "name": item.get("title", ""),
                    "description": item.get("description", "")[:400],
                    "url": item.get("url", ""),
                    "score": score,
                })
    return out


def _keyword_search(query: str, k: int) -> List[Dict[str, Any]]:
    terms = query.lower().split()

    def score(doc: Dict) -> float:
        text = " ".join([
            doc.get("name", ""), doc.get("title", ""),
            doc.get("description", ""), doc.get("documentation", ""),
            doc.get("country", {}).get("name", ""),
        ]).lower()
        return float(sum(text.count(t) for t in terms))

    scored: List[Dict[str, Any]] = []
    for tech in _tech_data:
        s = score(tech)
        if s > 0:
            scored.append({
                "type": "technology", "id": tech["id"],
                "name": tech.get("name", ""),
                "description": tech.get("description", "")[:400],
                "category": tech.get("category", {}),
                "provider_node_ids": tech.get("provider_node_ids", []),
                "score": s,
            })
    for node in _nodes_data:
        s = score(node)
        if s > 0:
            scored.append({
                "type": "node", "id": node["id"],
                "name": node.get("name", ""),
                "description": node.get("description", "")[:400],
                "country": node.get("country", {}),
                "offer_technology_ids": node.get("offer_technology_ids", []),
                "score": s,
            })
    for page in _website_data:
        s = score(page)
        if s > 0:
            scored.append({
                "type": "page", "id": page["id"],
                "name": page.get("title", ""),
                "description": page.get("description", "")[:400],
                "url": page.get("url", ""),
                "score": s,
            })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


async def read_tech_details(tech_id: str) -> Dict[str, Any]:
    """Return full details of a technology by its short ID."""
    await ensure_loaded()
    item = _tech_by_id(tech_id)
    if not item:
        return {"error": f"Technology '{tech_id}' not found"}
    return {
        "id": item["id"],
        "name": item.get("name", ""),
        "description": item.get("description", ""),
        "documentation": item.get("documentation", "")[:1500],
        "category": item.get("category", {}),
        "abbr": item.get("abbr", ""),
        "provider_node_ids": item.get("provider_node_ids", []),
    }


async def read_node_details(node_id: str) -> Dict[str, Any]:
    """Return full details of a node/facility by its short ID."""
    await ensure_loaded()
    item = _node_by_id(node_id)
    if not item:
        return {"error": f"Node '{node_id}' not found"}
    return {
        "id": item["id"],
        "name": item.get("name", ""),
        "description": item.get("description", ""),
        "documentation": item.get("documentation", "")[:1500],
        "country": item.get("country", {}),
        "offer_technology_ids": item.get("offer_technology_ids", []),
    }


async def read_nodes_by_country(country_code: str) -> List[Dict[str, Any]]:
    """Return all nodes in a country (ISO 2-letter code, e.g. 'DE')."""
    await ensure_loaded()
    results = []
    code = country_code.upper()
    for node in _nodes_data:
        c = node.get("country", {})
        if c.get("iso_a2", "").upper() == code:
            results.append({
                "id": node["id"],
                "name": node.get("name", ""),
                "description": node.get("description", "")[:300],
                "offer_technology_ids": node.get("offer_technology_ids", []),
            })
    return results


async def get_country_codes() -> Dict[str, str]:
    """Return mapping of country name → ISO-2 code for all countries with nodes."""
    await ensure_loaded()
    mapping: Dict[str, str] = {}
    for node in _nodes_data:
        c = node.get("country", {})
        name = c.get("name", "")
        code = c.get("iso_a2", "")
        if name and code:
            mapping[name] = code.upper()
    return mapping


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _tech_by_id(tech_id: str) -> Optional[Dict]:
    for t in _tech_data:
        if t.get("id") == tech_id:
            return t
    return None


def _node_by_id(node_id: str) -> Optional[Dict]:
    for n in _nodes_data:
        if n.get("id") == node_id:
            return n
    return None


def _page_by_id(page_id: str) -> Optional[Dict]:
    for p in _website_data:
        if p.get("id") == page_id:
            return p
    return None
