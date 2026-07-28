# EMBEDDER - Three-Layer Memory Chunking

## Overview

This tool processes source text files and generates embeddings using a **three-layer chunking strategy** for optimal retrieval at multiple granularities.

## Three Layers

### Layer 3: Document Level
- The full source document embedded as a single vector
- Best for: "What is this document about?" queries
- Captures: Overall themes, structure, high-level concepts

### Layer 2: Section Level  
- Text split into 512-2048 character chunks at sentence boundaries
- Each chunk embedded individually
- Best for: "What happened in this section?" queries
- Captures: Related facts in context, scene summaries

### Layer 1: Fact Level
- Each section chunk sent to LLM for semantic splitting into discrete memory entries
- Each entry describes a single fact, event, or trait
- Separated by `<memory-split>` tags
- Best for: "What did X say about Y?" queries
- Captures: Precise atomic information

## Linking Structure

```
Layer 3 (document)
├── hash: <full_doc_hash>
└── text: <full_source>

Layer 2 (section)  
├── hash: <chunk_hash>
├── parent_hash: <full_doc_hash>
└── text: <chunk>

Layer 1 (fact)
├── hash: <memory_hash>
├── parent_hash: <chunk_hash>
└── text: <single_memory>
```

This hierarchy enables:
- Drilling down from document → section → specific fact
- Walking up from fact → section context → full document
- Hybrid search combining all three layers

## Batch Embedding

Texts are embedded in batches of 100 using `ollama.embed()` for efficiency:
- Single API call per 100 texts
- Fallback to individual embedding if batch fails
- Progress logging throughout

## Configuration

Edit `memory_builder.py` to adjust:
- `CHAT_MODEL`: LLM for semantic splitting (default: gemma3:12b)
- `EMBED_MODEL`: Embedding model (default: mxbai-embed-large)
- `BATCH_SIZE`: Embeddings per batch (default: 100)
- `CHUNK_SIZE_MIN/MAX`: Layer-2 chunk boundaries (512-2048)

## Usage

```batch
RUN-EMBEDDER.BAT
```

Or directly:
```bash
python memory_builder.py
```

Place source `.txt` files in `source_texts/` directory. Output written to `RESULT.jsonl`.

## Output Format

JSONL with one record per line:
```json
{"layer": 3, "hash": "...", "text": "...", "embedding": [...], "source": "file.txt"}
{"layer": 2, "hash": "...", "text": "...", "embedding": [...], "source": "file.txt", "parent_hash": "..."}
{"layer": 1, "hash": "...", "text": "...", "embedding": [...], "source": "file.txt", "parent_hash": "..."}
```

Records sorted by layer descending (3 → 2 → 1) then by hash.
