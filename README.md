# Task 4: Maintenance RAG Assistant

## Setup
    pip install -r ../requirements.txt
    export LLM_API_KEY=your_groq_key     # PowerShell: $env:LLM_API_KEY="your_key"
    python rag.py "Why does my pump sound like it has gravel inside?"

For another OpenAI-compatible provider, set `LLM_BASE_URL` and `LLM_MODEL`.
The first run downloads the embedding model.

## How it works
1. `chunk_documents`: one chunk per section (max about 500 characters), with the title and heading kept for context.
2. `build_index`: all-MiniLM-L6-v2 embeddings stored in an in-memory Chroma collection.
3. `retrieve`: top 3 by cosine distance, each logged.
4. `answer`: temperature 0, context-only prompt, fixed refusal sentence.

## Sample inputs
- "Why does my pump sound like it has gravel inside?" (retrieval should include the cavitation chunk)
- "My 4-20 mA signal reads zero. What is wrong?" (should include the 4-20 mA chunk)
- "How do I service a hydraulic press?" (not in the documents; should refuse)

## Sample outputs
`python rag.py --samples` runs the three questions and saves the retrieved chunks and answers to `outputs/sample_run.txt`.

## Assumptions, trade-offs, production
- The documents are small, self-written samples, not validated safety procedures.
- The index is rebuilt each run: simple, but it would not scale.
- Prompt-based grounding reduces hallucination but cannot guarantee it.
- In production: persistent store, distance threshold, hybrid search, reranking and a retrieval/faithfulness evaluation set.
