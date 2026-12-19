from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(".")
DATA_DIR = ROOT / "data"
PROMPTS_DIR = ROOT / "prompts"
CHROMA_DIR = ROOT / "chroma_store"
DRAFT_REPORT_PATH = ROOT / "reports" / "partD_support_assistant_draft.md"

REQUIRED_PROMPTS = [
    "triage_zero_shot.txt",
    "triage_few_shot.txt",
    "rag_answer.txt",
    "judge_rubric.txt",
]

CATEGORIES = [
    "order_status",
    "refund_or_payment",
    "delivery_delay",
    "wrong_or_missing_items",
    "account_or_app",
    "other",
]


def load_help_center() -> list[dict]:
    path = DATA_DIR / "help_center.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for key in ("docs", "documents", "articles", "items"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
    docs = []
    for i, item in enumerate(raw):
        doc_id = str(item.get("doc_id") or item.get("id") or f"doc_{i}")
        title = str(item.get("title") or "")
        body = str(item.get("text") or item.get("content") or item.get("body") or "")
        docs.append({"doc_id": doc_id, "text": f"{title} {body}".strip()})
    return docs


def load_golden_set() -> list[dict]:
    path = DATA_DIR / "golden_set.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for key in ("questions", "items", "cases", "data"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
    rows = []
    for item in raw:
        q = str(item.get("question") or item.get("query") or "")
        expected = (
            item.get("expected_doc_ids")
            or item.get("doc_ids")
            or item.get("expected_doc_id")
            or []
        )
        if isinstance(expected, str):
            expected = [expected]
        rows.append({"question": q, "expected": [str(x) for x in expected]})
    return rows


def quick_triage_category(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("refund", "charged", "double", "payment", "upi", "invoice")):
        return "refund_or_payment"
    if any(k in t for k in ("late", "delay", "slow", "rider", "minutes", "eta")):
        return "delivery_delay"
    if any(k in t for k in ("missing", "wrong", "cold", "spill", "item")):
        return "wrong_or_missing_items"
    if any(k in t for k in ("login", "otp", "password", "account", "address", "app")):
        return "account_or_app"
    if any(k in t for k in ("where", "status", "track", "order")):
        return "order_status"
    return "other"


def main() -> None:
    docs = load_help_center()
    golden = load_golden_set()

    tickets_path = DATA_DIR / "tickets.csv"
    tickets = pd.read_csv(tickets_path) if tickets_path.exists() else pd.DataFrame()

    missing_prompts = [p for p in REQUIRED_PROMPTS if not (PROMPTS_DIR / p).exists()]

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "doc_count": len(docs),
        "backend": "tfidf_smoke_manifest",
        "has_index_meta": (CHROMA_DIR / "index_meta.json").exists(),
    }
    (CHROMA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    hits_at_1 = 0
    hits_at_3 = 0
    valid_q = 0
    if docs and golden:
        corpus = [f"{d['doc_id']}: {d['text']}" for d in docs]
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform(corpus)
        for row in golden:
            q = row["question"]
            expected = set(row["expected"])
            if not q or not expected:
                continue
            valid_q += 1
            scores = cosine_similarity(vec.transform([q]), mat).ravel()
            top_ids = [docs[i]["doc_id"] for i in np.argsort(-scores)[:3]]
            if top_ids[0] in expected:
                hits_at_1 += 1
            if any(doc_id in expected for doc_id in top_ids):
                hits_at_3 += 1

    rec_at_1 = hits_at_1 / valid_q if valid_q else 0.0
    rec_at_3 = hits_at_3 / valid_q if valid_q else 0.0

    counts = Counter()
    if not tickets.empty:
        text_col = next(
            (c for c in ("ticket_text", "text", "message", "body", "subject", "description") if c in tickets.columns),
            tickets.columns[0],
        )
        for val in tickets[text_col].fillna("").astype(str):
            counts[quick_triage_category(val)] += 1

    print("=== Part D Starter / Smoke Check ===")
    print(f"Docs: {len(docs)} | Golden Qs: {valid_q} | Tickets: {len(tickets)}")
    print(f"TF-IDF Recall@1: {rec_at_1:.4f} | Recall@3: {rec_at_3:.4f}")
    print(f"Missing prompts: {missing_prompts}")

    lines = [
        "# Part D - Draft Smoke Check",
        "",
        f"- Help center docs: **{len(docs)}**",
        f"- Golden questions evaluated: **{valid_q}**",
        f"- TF-IDF Recall@1: **{rec_at_1:.4f}** | Recall@3: **{rec_at_3:.4f}**",
        f"- Missing prompts: `{missing_prompts}`",
        "",
        "| Category | Ticket Count |",
        "| :--- | :---: |",
    ]
    for cat in CATEGORIES:
        lines.append(f"| {cat} | {counts[cat]} |")

    DRAFT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRAFT_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {DRAFT_REPORT_PATH}")


if __name__ == "__main__":
    main()
