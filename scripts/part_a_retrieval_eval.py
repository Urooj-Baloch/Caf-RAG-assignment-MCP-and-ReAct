"""
PART A - RAG retrieval evaluation and improvement comparison.

    python scripts/part_a_retrieval_eval.py            # real E5 model (use this for the report)

Covers assignment items 1-5:
  * loads the café documents, embeds them, stores them in ChromaDB (in memory)
  * runs 8 questions and prints the retrieved passages + a relevance check
  * compares BASELINE (one document per file) with the IMPROVEMENT
    (one chunk per section + metadata, optionally a metadata filter, top-K 1/3)
  * shows queries where vector search finds the answer but exact keyword matching does not

Relevance is judged automatically: a result is "relevant" if it contains the
known answer phrase in eval_data.py (verified against the files by the tests).
You should still read the printed passages and give your own one-line assessment.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, Report, backend_banner

import chromadb

from eval_data import RETRIEVAL_QUESTIONS, SEMANTIC_EXAMPLES
from server.chunking import TOPIC_BY_FILE, chunk_document
from server.config import CONFIG
from server.embeddings import E5_DOCUMENT_PREFIX, E5_QUERY_PREFIX, get_embedding_function

STOP = {"the", "a", "an", "of", "to", "and", "or", "is", "are", "in", "on", "at", "for", "do",
       "does", "you", "we", "i", "my", "me", "can", "it", "be", "by", "there", "any", "have",
       "how", "what", "where", "while", "anywhere", "here", "much", "long"}


def norm(text: str) -> str:
    return " ".join(text.split())


def build_collections(ef):
    """Steps 1-3 of the pipeline: load -> embed -> store (in memory)."""
    client = chromadb.Client()
    files = {p.name: p.read_text(encoding="utf-8")
             for p in sorted(CONFIG["documents_path"].glob("*.txt"))}

    base = client.create_collection("baseline", embedding_function=ef)
    base.add(ids=list(files),
             documents=[E5_DOCUMENT_PREFIX + t for t in files.values()],
             metadatas=[{"source": n, "topic": TOPIC_BY_FILE.get(n, "general")} for n in files])

    chunks = [c for n, t in files.items() for c in chunk_document(n, t)]
    imp = client.create_collection("chunked", embedding_function=ef)
    imp.add(ids=[c["id"] for c in chunks],
            documents=[E5_DOCUMENT_PREFIX + c["document"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks])
    return base, imp, files, chunks


def query(col, question, k, topic=None):
    res = col.query(query_texts=[E5_QUERY_PREFIX + question], n_results=k,
                    where={"topic": topic} if topic else None)
    out = []
    for doc, meta, dist, _id in zip(res["documents"][0], res["metadatas"][0],
                                    res["distances"][0], res["ids"][0]):
        out.append({"id": _id, "meta": meta, "distance": dist,
                    "text": doc.removeprefix(E5_DOCUMENT_PREFIX)})
    return out


def label(hit):
    sec = hit["meta"].get("section")
    return f'{hit["meta"]["source"]}' + (f' / {sec}' if sec else ' (whole file)')


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def keyword_search(chunks, question, k=1):
    """Exact keyword matching: count query words that appear verbatim in the chunk."""
    q = set(tokens(question))
    scored = []
    for c in chunks:
        shared = q & set(tokens(c["document"]))
        if shared:
            scored.append((len(shared), c, sorted(shared)))
    scored.sort(key=lambda s: -s[0])
    return scored[:k]


def evaluate(name, col, k, topic_oracle=False):
    rows, hits1, hitsk, rr, ctx = [], 0, 0, 0.0, 0
    for q in RETRIEVAL_QUESTIONS:
        topic = TOPIC_BY_FILE[q["expected_source"]] if topic_oracle else None
        hits = query(col, q["question"], k, topic)
        rel = [norm(q["expected_text"]) in norm(h["text"]) for h in hits]
        rank = next((i + 1 for i, r in enumerate(rel) if r), None)
        hits1 += bool(rel and rel[0]); hitsk += any(rel); rr += (1 / rank) if rank else 0
        ctx += sum(len(h["text"]) for h in hits)
        rows.append((q, hits, rel))
    n = len(RETRIEVAL_QUESTIONS)
    summary = {"config": name, "top1_correct": f"{hits1}/{n}", f"hit@{k}": f"{hitsk}/{n}",
               "MRR": round(rr / n, 3), "avg_context_chars": round(ctx / n)}
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "local"))
    args = ap.parse_args()
    r = Report("=" * 78 + "\nPART A - RAG retrieval evaluation\n" + "=" * 78)
    r.say(backend_banner())

    r.say("\n[1-3] Load documents -> embed -> store in ChromaDB")
    ef = get_embedding_function()
    base, imp, files, chunks = build_collections(ef)
    r.say(f"  loaded {len(files)} files ({sum(len(t) for t in files.values())} chars)")
    r.say(f"  baseline collection: {base.count()} documents (one per file)")
    r.say(f"  chunked  collection: {imp.count()} chunks (one per section, with metadata)")
    dims = len(imp.get(limit=1, include=["embeddings"])["embeddings"][0])
    r.say(f"  each text becomes a {dims}-dimensional vector; ChromaDB ranks by cosine distance (smaller = closer)")

    r.say("\n[4] Retrieval tests with BASELINE (whole files), top-K = 3")
    summaries = []
    s, rows = evaluate("baseline (whole file) k=3", base, 3)
    summaries.append(s)
    for q, hits, rel in rows:
        r.say(f"\n  {q['id']}: {q['question']}   (answer should be in {q['expected_source']})")
        for h, ok in zip(hits, rel):
            r.say(f"     {'RELEVANT  ' if ok else 'not relev.'} d={h['distance']:.3f}  {label(h)}  [{len(h['text'])} chars]")

    r.say("\n[5] IMPROVEMENT: chunk per section + metadata")
    for name, col, k, oracle in [
        ("chunked k=3", imp, 3, False),
        ("chunked k=1", imp, 1, False),
        ("chunked k=3 + topic filter (oracle*)", imp, 3, True),
    ]:
        s, rows = evaluate(name, col, k, oracle)
        summaries.append(s)
        if name == "chunked k=3":
            for q, hits, rel in rows:
                r.say(f"\n  {q['id']}: {q['question']}")
                for h, ok in zip(hits, rel):
                    r.say(f"     {'RELEVANT  ' if ok else 'not relev.'} d={h['distance']:.3f}  {label(h)}  [{len(h['text'])} chars]")
    r.say("  * oracle = the topic filter is chosen from the known answer; it is an upper bound,")
    r.say("    in the agent the LLM has to choose the topic itself.")

    r.say("\n[6] BEFORE / AFTER comparison (8 questions)")
    cols = ["config", "top1_correct", "hit@1", "hit@3", "MRR", "avg_context_chars"]
    r.say("  " + " | ".join(f"{c:<38}" if c == "config" else f"{c:<17}" for c in cols))
    for s in summaries:
        r.say("  " + " | ".join(f"{str(s.get(c, '-')):<38}" if c == "config" else f"{str(s.get(c, '-')):<17}" for c in cols))
    r.say("  (avg_context_chars = text handed to the LLM per question; smaller = less noise/cost)")

    r.say("\n[7] Semantic search vs EXACT keyword matching")
    sem = []
    for q in SEMANTIC_EXAMPLES:
        answer_words = set(tokens(q["expected_text"]))
        shared = sorted(set(tokens(q["question"])) & answer_words)
        kw = keyword_search(chunks, q["question"], 1)
        vec = query(imp, q["question"], 1)[0]
        vec_ok = norm(q["expected_text"]) in norm(vec["text"])
        if kw:
            kw_ok = norm(q["expected_text"]) in norm(kw[0][1]["document"])
            kw_desc = f'{kw[0][1]["metadata"]["source"]} / {kw[0][1]["metadata"]["section"]} (matched words: {kw[0][2]})'
        else:
            kw_ok, kw_desc = False, "NO MATCH AT ALL"
        r.say(f"\n  Query: \"{q['question']}\"")
        r.say(f"    words shared between query and the answer text: {shared or 'none'}")
        r.say(f"    keyword search -> {kw_desc}   correct: {kw_ok}")
        r.say(f"    vector search  -> {label(vec)} d={vec['distance']:.3f}   correct: {vec_ok}")
        sem.append({"query": q["question"], "keyword_correct": kw_ok, "vector_correct": vec_ok})
    wins = [s["query"] for s in sem if s["vector_correct"] and not s["keyword_correct"]]
    r.say(f"\n  Queries where vector search was right and keyword search was wrong: {len(wins)}/{len(sem)}")
    r.say("  Use one of those as the 'semantic search' example in the report (only if it appears above).")

    out = Path(args.out)
    r.save(out / "part_a_retrieval.txt")
    (out / "part_a_retrieval.json").write_text(json.dumps(
        {"backend": CONFIG["embedding_backend"], "summaries": summaries, "semantic": sem}, indent=2),
        encoding="utf-8")
    r.say(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
