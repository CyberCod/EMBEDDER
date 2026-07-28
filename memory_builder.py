"""
EMBEDDER v2.2 - Modular architecture for:
1. Accuracy - configurable models, three-layer chunking
2. Batch processing - batches of 100 with RAM cleanup
3. Supplemental additions - incremental updates, edited files replace old records

Config-driven design. Edit EMBEDDER.yaml to change behavior.
"""

import os
import json
import hashlib
import ollama
import time
import gc
import yaml
from datetime import datetime
from pathlib import Path
from typing import Optional

# === CONFIGURATION ===

DEFAULT_CONFIG = {
    "models": {
        "chat": "gemma3:12b",
        "embed": "nomic-embed-text",
    },
    "chunking": {
        "layer2_min": 512,
        "layer2_max": 2048,
        "split_tag": "<memory-split>",
    },
    "batch": {
        "size": 100,
    },
    "paths": {
        "source_dir": "source_texts",
        "output_file": "RESULT.jsonl",
        "state_file": "EMBEDDER_STATE.json",
    },
    "logging": {
        "verbose": True,
    },
}

def load_config(config_path: str = "EMBEDDER.yaml") -> dict:
    """Load config from YAML, creating default if missing."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        result = DEFAULT_CONFIG.copy()
        for key in config:
            if isinstance(config[key], dict) and key in result:
                result[key].update(config[key])
            else:
                result[key] = config[key]
        return result
    else:
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(DEFAULT_CONFIG, f, default_flow_style=False)
        return DEFAULT_CONFIG.copy()


def log(msg: str, config: dict):
    """Timestamped logging."""
    if config.get("logging", {}).get("verbose", True):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] {msg}")


def get_hash(text: str) -> str:
    """SHA-256 hash for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# === CHUNKING ===

def split_layer2(text: str, min_size: int, max_size: int) -> list[str]:
    """Split text into layer-2 chunks at sentence boundaries."""
    chunks = []
    current = ""
    for line in text.splitlines(keepends=True):
        current += line
        if len(current) >= min_size:
            if len(current) >= max_size or line.endswith(('.', '!', '?', '\n')):
                chunks.append(current.strip())
                current = ""
    if current.strip():
        chunks.append(current.strip())
    if not chunks and text.strip():
        chunks.append(text.strip())
    return chunks


def llm_split_layer1(text: str, config: dict) -> list[str]:
    """Use LLM to semantically split into layer-1 memory entries."""
    tag = config["chunking"]["split_tag"]
    model = config["models"]["chat"]
    
    prompt = (
        "Divide the following text into third-person memory entries. "
        "Each entry should describe a single fact, event, or characteristic. "
        f"Separate each memory with the tag {tag}. "
        "Do not add titles, summaries, or commentary.\n\n" + text
    )
    
    try:
        response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
        content = response['message']['content']
        memories = [m.strip() for m in content.split(tag) if m.strip()]
        return memories
    except Exception as e:
        log(f"LLM split failed: {e}", config)
        return [text]


# === EMBEDDING ===

def embed_batch(texts: list[str], model: str) -> list[list[float]]:
    """Embed texts in a single batch call."""
    result = ollama.embed(model=model, input=texts)
    return result["embeddings"]


# === STATE MANAGEMENT ===

class EmbedderState:
    """Tracks what's been embedded to enable incremental updates."""
    
    def __init__(self, config: dict):
        self.config = config
        self.state_path = config["paths"]["state_file"]
        self.state = self._load_state()
    
    def _load_state(self) -> dict:
        """Load or create state file."""
        if os.path.exists(self.state_path):
            with open(self.state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            if isinstance(state.get("hashes"), list):
                state["hashes"] = set(state["hashes"])
            else:
                state["hashes"] = set()
            if "files" not in state:
                state["files"] = {}
            if "file_hashes" not in state:
                state["file_hashes"] = {}
            return state
        return {
            "files": {},
            "hashes": set(),
            "file_hashes": {},
        }
    
    def save(self):
        """Persist state to disk."""
        state_copy = self.state.copy()
        state_copy["hashes"] = list(state_copy["hashes"])
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(state_copy, f, indent=2)
    
    def file_hash(self, filepath: str) -> str:
        """Hash of file contents."""
        with open(filepath, "r", encoding="utf-8") as f:
            return get_hash(f.read())
    
    def needs_processing(self, filepath: str) -> bool:
        """Check if file is new or modified."""
        filename = os.path.basename(filepath)
        current_hash = self.file_hash(filepath)
        if filename not in self.state["files"]:
            return True
        return self.state["files"][filename].get("hash") != current_hash
    
    def mark_processed(self, filepath: str, record_hashes: list[str]):
        """Mark file as processed, tracking all its record hashes."""
        filename = os.path.basename(filepath)
        self.state["files"][filename] = {
            "hash": self.file_hash(filepath),
            "processed_at": datetime.now().isoformat(),
            "record_count": len(record_hashes),
        }
        self.state["file_hashes"][filename] = record_hashes
        self.save()
    
    def add_hash(self, text_hash: str):
        """Add a text hash to tracking."""
        self.state["hashes"].add(text_hash)
    
    def has_hash(self, text_hash: str) -> bool:
        """Check if text hash already exists."""
        return text_hash in self.state["hashes"]
    
    def get_file_hashes(self, filename: str) -> list[str]:
        """Get all record hashes for a file."""
        return self.state["file_hashes"].get(filename, [])
    
    def remove_file_hashes(self, filename: str):
        """Remove all hashes associated with a file."""
        old_hashes = self.state["file_hashes"].get(filename, [])
        for h in old_hashes:
            self.state["hashes"].discard(h)
        if filename in self.state["file_hashes"]:
            del self.state["file_hashes"][filename]
        if filename in self.state["files"]:
            del self.state["files"][filename]


# === MAIN PROCESSOR ===

class Embedder:
    """Three-layer embedder with batch processing and incremental updates."""
    
    def __init__(self, config: dict):
        self.config = config
        self.state = EmbedderState(config)
        self.records_by_hash: dict[str, dict] = {}
        self.pending_embeddings: list[dict] = []
    
    def load_existing_records(self):
        """Load existing records from output file."""
        output_path = self.config["paths"]["output_file"]
        if os.path.exists(output_path):
            with open(output_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        self.records_by_hash[record["hash"]] = record
                        self.state.add_hash(record["hash"])
            log(f"Loaded {len(self.records_by_hash)} existing records", self.config)
    
    def remove_file_records(self, filename: str):
        """Remove all records from a file (for reprocessing edits)."""
        old_hashes = self.state.get_file_hashes(filename)
        removed = 0
        for h in old_hashes:
            if h in self.records_by_hash:
                del self.records_by_hash[h]
                removed += 1
        self.state.remove_file_hashes(filename)
        if removed:
            log(f"Removed {removed} old records from {filename}", self.config)
    
    def process_file(self, filepath: str) -> int:
        """Process a single source file with three-layer chunking."""
        filename = os.path.basename(filepath)
        
        if not self.state.needs_processing(filepath):
            log(f"Skipping unchanged file: {filename}", self.config)
            return 0
        
        log(f"Processing: {filename}", self.config)
        
        # Remove old records for modified files
        self.remove_file_records(filename)
        
        with open(filepath, "r", encoding="utf-8") as f:
            source_text = f.read()
        
        if not source_text.strip():
            return 0
        
        source_hash = get_hash(source_text)
        record_hashes = []
        
        # Layer 3: Full document
        self.pending_embeddings.append({
            "layer": 3,
            "text": source_text,
            "hash": source_hash,
            "parent_hash": None,
            "source": filename,
        })
        self.state.add_hash(source_hash)
        record_hashes.append(source_hash)
        
        # Layer 2: Section chunks
        cfg = self.config["chunking"]
        chunks = split_layer2(source_text, cfg["layer2_min"], cfg["layer2_max"])
        
        layer2_hashes = []
        for chunk in chunks:
            chunk_hash = get_hash(chunk)
            layer2_hashes.append(chunk_hash)
            
            self.pending_embeddings.append({
                "layer": 2,
                "text": chunk,
                "hash": chunk_hash,
                "parent_hash": source_hash,
                "source": filename,
            })
            self.state.add_hash(chunk_hash)
            record_hashes.append(chunk_hash)
        
        # Layer 1: Memory entries
        for chunk_idx, chunk in enumerate(chunks):
            memories = llm_split_layer1(chunk, self.config)
            for mem in memories:
                mem_hash = get_hash(mem)
                self.pending_embeddings.append({
                    "layer": 1,
                    "text": mem,
                    "hash": mem_hash,
                    "parent_hash": layer2_hashes[chunk_idx],
                    "source": filename,
                })
                self.state.add_hash(mem_hash)
                record_hashes.append(mem_hash)
        
        self.state.mark_processed(filepath, record_hashes)
        log(f"Queued {len(record_hashes)} records from {filename}", self.config)
        
        return len(record_hashes)
    
    def flush_embeddings(self):
        """Process pending embeddings in batches of 100 with RAM cleanup."""
        if not self.pending_embeddings:
            return
        
        batch_size = self.config["batch"]["size"]
        model = self.config["models"]["embed"]
        total = len(self.pending_embeddings)
        
        log(f"Embedding {total} texts in batches of {batch_size}...", self.config)
        
        processed = 0
        while self.pending_embeddings:
            batch = self.pending_embeddings[:batch_size]
            self.pending_embeddings = self.pending_embeddings[batch_size:]
            
            texts = [item["text"] for item in batch]
            
            try:
                embeddings = embed_batch(texts, model)
            except Exception as e:
                log(f"Batch failed, falling back: {e}", self.config)
                embeddings = []
                for text in texts:
                    try:
                        r = ollama.embeddings(model=model, prompt=text)
                        embeddings.append(r["embedding"])
                    except:
                        embeddings.append(None)
            
            for item, embedding in zip(batch, embeddings):
                if embedding is None:
                    continue
                
                record = {
                    "layer": item["layer"],
                    "hash": item["hash"],
                    "text": item["text"],
                    "embedding": embedding,
                    "source": item["source"],
                }
                if item["parent_hash"]:
                    record["parent_hash"] = item["parent_hash"]
                
                self.records_by_hash[item["hash"]] = record
            
            processed += len(batch)
            log(f"  Batch {processed}/{total} complete", self.config)
            
            # Clear RAM after each batch
            gc.collect()
    
    def save_output(self):
        """Write all records to output file."""
        output_path = self.config["paths"]["output_file"]
        
        records = list(self.records_by_hash.values())
        records.sort(key=lambda r: (-r["layer"], r["hash"]))
        
        with open(output_path, "w", encoding="utf-8") as f:
            for record in records:
                json.dump(record, f)
                f.write("\n")
        
        log(f"Saved {len(records)} records to {output_path}", self.config)
    
    def run(self):
        """Main entry point."""
        start_time = time.time()
        
        log("=" * 50, self.config)
        log("EMBEDDER v2.2 - Three-Layer Chunking", self.config)
        log("=" * 50, self.config)
        
        self.load_existing_records()
        
        source_dir = self.config["paths"]["source_dir"]
        if not os.path.exists(source_dir):
            log(f"Source directory not found: {source_dir}", self.config)
            return
        
        files = [f for f in os.listdir(source_dir) if f.lower().endswith(".txt")]
        log(f"Found {len(files)} source files", self.config)
        
        total_added = 0
        for filename in files:
            filepath = os.path.join(source_dir, filename)
            added = self.process_file(filepath)
            total_added += added
            
            # Flush periodically to keep RAM low
            if len(self.pending_embeddings) >= self.config["batch"]["size"] * 2:
                self.flush_embeddings()
        
        self.flush_embeddings()
        self.save_output()
        
        elapsed = time.time() - start_time
        log("=" * 50, self.config)
        log(f"Complete: {total_added} new records in {elapsed:.1f}s", self.config)
        log("=" * 50, self.config)


def main():
    config = load_config()
    embedder = Embedder(config)
    embedder.run()


if __name__ == "__main__":
    main()
