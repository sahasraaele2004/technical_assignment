"""Minimal RAG: chunk -> embed -> store (Chroma) -> retrieve -> grounded answer."""
import logging
import os
import re
import sys
from pathlib import Path
import chromadb

DOCS = Path(__file__).parent / "docs"
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
SAMPLES = [
    "Why does my pump sound like it has gravel inside?",
    "My 4-20 mA signal reads zero. What is wrong?",
    "How do I service a hydraulic press?",
]
REFUSAL = "I don't know based on the provided documents."
SYSTEM = ("You are a maintenance assistant. Answer ONLY from the context. Cite chunk ids in "
          f"square brackets. If the context does not contain the answer, reply exactly: {REFUSAL}")
log = logging.getLogger("rag")

def chunk_documents(max_chars=500):
    """One chunk per '##' section; long sections are split at sentence boundaries."""
    chunks = []
    for path in sorted(DOCS.glob("*.md")):
        title, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
        n = 0
        for section in sections:
            heading, _, body = section.partition("\n")
            prefix = f"{title.lstrip('# ').strip()} - {heading.strip()}: "
            buf = ""
            for sentence in re.split(r"(?<=[.!?])\s+", body.strip()):
                if buf and len(buf) + len(sentence) > max_chars:
                    chunks.append((f"{path.stem}-{n}", prefix + buf.strip()))
                    n, buf = n + 1, ""
                buf += sentence + " "
            chunks.append((f"{path.stem}-{n}", prefix + buf.strip()))
            n += 1
    return chunks

def build_index(embedding_function=None):
    # Chroma's default embedder is all-MiniLM-L6-v2 (downloaded on first run).
    kwargs = {"embedding_function": embedding_function} if embedding_function else {}
    col = chromadb.EphemeralClient().get_or_create_collection(
        "maintenance", metadata={"hnsw:space": "cosine"}, **kwargs)
    ids, texts = zip(*chunk_documents())
    col.upsert(ids=list(ids), documents=list(texts))
    return col

def retrieve(col, query, k=3):
    r = col.query(query_texts=[query], n_results=k)
    hits = list(zip(r["ids"][0], r["documents"][0], r["distances"][0]))
    for cid, text, dist in hits:
        log.info("retrieved %s (distance %.3f): %s", cid, dist, text)
    return hits

def answer(query, hits):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=BASE_URL)
    context = "\n".join(f"[{cid}] {text}" for cid, text, _ in hits)
    res = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}])
    return res.choices[0].message.content

def run_samples(col):
    """Run the sample questions and save the real output, including retrieved chunks."""
    out = Path(__file__).parent / "outputs" / "sample_run.txt"
    lines = [f"Model: {MODEL}"]
    for q in SAMPLES:
        hits = retrieve(col, q)
        lines += ["", f"Question: {q}", "Retrieved chunks:"]
        lines += [f"  [{cid}] (distance {d:.3f}) {text}" for cid, text, d in hits]
        lines.append(f"Answer: {answer(q, hits)}")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved to {out}")

def main():
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    if not os.getenv("LLM_API_KEY"):
        sys.exit("Set LLM_API_KEY first (see README).")
    col = build_index()
    if sys.argv[1:] == ["--samples"]:
        return run_samples(col)
    queries = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else iter(lambda: input("\nQuestion (blank to quit): "), "")
    for q in queries:
        print("\nAnswer:", answer(q, retrieve(col, q)))

if __name__ == "__main__":
    main()
