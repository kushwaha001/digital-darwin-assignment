"""MCP server `helpdesk_kb`: search and read help articles (KB-*.md in DOCS_DIR)."""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import docs_dir  # noqa: E402

from mcp.server.mcpserver import MCPServer  # noqa: E402

server = MCPServer("helpdesk_kb")

# Small Hinglish -> English bridge so Hinglish queries can match English articles and the other way round.
SYNONYMS = {
    "kharab": "damaged spoiled", "toota": "broken damaged", "tuta": "broken damaged", "leak": "leaking damaged",
    "galat": "wrong", "nahi": "missing not", "mila": "received", "missing": "missing", "late": "late delay",
    "der": "late delay", "deri": "late delay", "paisa": "refund money", "wapas": "refund return",
    "refund": "refund", "kab": "when status", "aayega": "status when", "doodh": "milk perishable",
    "ande": "eggs perishable", "sabzi": "vegetables perishable", "coupon": "coupon discount",
    "delivery": "delivery", "gold": "gold wallet instant", "wallet": "wallet", "cancel": "cancel",
    "expired": "expiry", "spoiled": "damaged", "broken": "damaged", "leaking": "damaged",
    "damaged": "damaged", "wrong": "wrong", "status": "status", "fee": "fee",
}
STOP = set("the a an is are was were to of in on for and or my me i we you your it this that with at by be "
           "hai hain ka ki ke ko se mein mera meri mere aur toh bhi kya please pls".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP or len(w) < 2:
            continue
        out.append(w)
        if w in SYNONYMS:
            out.extend(SYNONYMS[w].split())
    return out


def load_articles() -> dict[str, dict]:
    arts = {}
    for p in sorted(Path(docs_dir()).glob("KB-*.md")):
        text = p.read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        title = lines[0].lstrip("# ").strip() if lines else p.stem
        arts[p.stem] = {"id": p.stem, "title": title, "text": text}
    return arts


class BM25:
    def __init__(self, arts: dict[str, dict], k1: float = 1.4, b: float = 0.75):
        self.ids = list(arts)
        # Title counted twice so it weighs more than body text.
        self.docs = [tokenize(arts[i]["title"] * 2 + " " + arts[i]["text"]) for i in self.ids]
        self.tf = [Counter(d) for d in self.docs]
        self.avg = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s, dl = 0.0, len(self.docs[i])
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            if s > 0:
                scores.append((self.ids[i], round(s, 3)))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]


_ARTS = load_articles()
_INDEX = BM25(_ARTS)


@server.tool()
def kb_search(query: str, top_k: int = 3) -> dict:
    """Search the Saathi Mart help articles (English and Hinglish). Returns the best matching article IDs,
    titles, scores and a short snippet. Use it to find the policy article that supports a reply."""
    top_k = max(1, min(int(top_k), 10))
    hits = _INDEX.search(query, top_k)
    return {"query": query, "results": [
        {"article_id": a, "title": _ARTS[a]["title"], "score": s,
         "snippet": " ".join(_ARTS[a]["text"].split()[:40])} for a, s in hits]}


@server.tool()
def kb_get_article(article_id: str) -> dict:
    """Get the full text of one help article by its ID, for example KB-007."""
    aid = article_id.strip().upper()
    if aid not in _ARTS:
        return {"error": "not_found", "article_id": aid}
    a = _ARTS[aid]
    return {"article_id": aid, "title": a["title"], "text": a["text"]}


if __name__ == "__main__":
    server.run("stdio")
