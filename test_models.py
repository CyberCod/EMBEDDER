"""Compare embedding models for quality and speed."""
import ollama
import time
import numpy as np

# Test queries and documents
QUERIES = [
    "What did Ava say about her father?",
    "How does the magic system work?",
    "Who is the main antagonist?",
]

DOCUMENTS = [
    "Ava Rockford spoke bitterly about her father, describing him as a controlling businessman who never approved of her artistic pursuits.",
    "The magic system operates through crystalline conduits that channel ambient energy from the surrounding environment.",
    "Lord Blackwood emerged as the primary antagonist, orchestrating events from the shadows to destabilize the kingdom.",
    "The northern mountains are home to ancient dragons that have slumbered for centuries.",
    "Character sheets include personality traits, physical descriptions, and relationship dynamics.",
]

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def test_model(model_name):
    print(f"\n{'='*50}")
    print(f"Testing: {model_name}")
    print(f"{'='*50}")
    
    # Embed documents
    start = time.time()
    try:
        result = ollama.embed(model=model_name, input=DOCUMENTS)
        doc_embeddings = result['embeddings']
        embed_time = time.time() - start
        dims = len(doc_embeddings[0])
        print(f"Dimensions: {dims}")
        print(f"Embedded {len(DOCUMENTS)} docs in {embed_time:.2f}s ({embed_time/len(DOCUMENTS):.3f}s/doc)")
    except Exception as e:
        print(f"Error embedding: {e}")
        return
    
    # Test queries
    print("\nQuery results (top 2 matches):")
    for query in QUERIES:
        start = time.time()
        q_result = ollama.embed(model=model_name, input=[query])
        q_embedding = q_result['embeddings'][0]
        q_time = time.time() - start
        
        # Find best matches
        scores = [(cosine_similarity(q_embedding, d), i) for i, d in enumerate(doc_embeddings)]
        scores.sort(reverse=True)
        
        print(f"\n  Q: {query}")
        print(f"    Query time: {q_time:.3f}s")
        for score, idx in scores[:2]:
            print(f"    [{score:.3f}] {DOCUMENTS[idx][:60]}...")

if __name__ == "__main__":
    MODELS = [
        "mxbai-embed-large",
        "nomic-embed-text",
        "bge-m3",
    ]
    
    for model in MODELS:
        try:
            test_model(model)
        except Exception as e:
            print(f"Failed to test {model}: {e}")
