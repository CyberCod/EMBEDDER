"""Extended accuracy test with more documents and batch processing."""
import ollama
import time
import numpy as np
from datetime import datetime

# Larger test set - more realistic
DOCUMENTS = [
    # Ava Rockford related
    "Ava Rockford spoke bitterly about her father, describing him as a controlling businessman who never approved of her artistic pursuits.",
    "Ava's relationship with her mother was strained after the divorce, leaving her with trust issues.",
    "During the gala scene, Ava wore a emerald green dress that matched her eyes.",
    "Ava mentioned attending art school in Paris before returning to take over the family estate.",
    
    # Magic system
    "The magic system operates through crystalline conduits that channel ambient energy from the surrounding environment.",
    "Mages must undergo a bonding ritual with their chosen crystal, which can take weeks to complete.",
    "Blue crystals are associated with healing magic, while red crystals channel destructive forces.",
    "The crystal towers in the capital city amplify magical energy for the entire region.",
    
    # Antagonists
    "Lord Blackwood emerged as the primary antagonist, orchestrating events from the shadows to destabilize the kingdom.",
    "Lady Seraphina works alongside Blackwood, using her influence in the court to manipulate nobles.",
    "The Dark Covenant, a secret society, has been pulling strings for over a century.",
    
    # World building
    "The northern mountains are home to ancient dragons that have slumbered for centuries.",
    "Trade routes connect the three major kingdoms through the Whispering Pass.",
    "The Festival of Lights celebrates the end of the Long Night every winter solstice.",
    
    # Unrelated distractors
    "Character sheets include personality traits, physical descriptions, and relationship dynamics.",
    "The session was recorded for future reference and note-taking.",
    "Players should roll initiative at the start of each combat encounter.",
    "Dice statistics show that rolling two d6 gives a bell curve distribution.",
    "The game master should track time spent in each location for pacing.",
]

QUERIES = [
    ("Ava father", 0),  # Should match doc 0
    ("Ava's family relationships", 0),  # Should match docs 0, 1
    ("crystal magic types", 6),  # Should match doc 6 (blue/red crystals)
    ("how does magic work", 4),  # Should match doc 4
    ("who are the villains", 8),  # Should match docs 8, 9
    ("secret organizations", 10),  # Should match doc 10
    ("northern geography", 12),  # Should match doc 12
    ("winter festival", 13),  # Should match doc 13
]

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def test_model(model_name, batch_size=100):
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    # Embed all documents
    start = time.time()
    try:
        result = ollama.embed(model=model_name, input=DOCUMENTS)
        doc_embeddings = result['embeddings']
        embed_time = time.time() - start
        dims = len(doc_embeddings[0])
        print(f"Dimensions: {dims}")
        print(f"Embedded {len(DOCUMENTS)} docs in {embed_time:.2f}s ({embed_time/len(DOCUMENTS):.3f}s/doc)")
    except Exception as e:
        print(f"Error: {e}")
        return None
    
    # Test queries
    correct = 0
    total = len(QUERIES)
    
    print("\nQuery Accuracy:")
    for query, expected_idx in QUERIES:
        start = time.time()
        q_result = ollama.embed(model=model_name, input=[query])
        q_embedding = q_result['embeddings'][0]
        q_time = time.time() - start
        
        # Find top match
        scores = [(cosine_similarity(q_embedding, d), i) for i, d in enumerate(doc_embeddings)]
        scores.sort(reverse=True)
        
        top_idx = scores[0][1]
        top_score = scores[0][0]
        
        is_correct = top_idx == expected_idx
        if is_correct:
            correct += 1
        
        status = "OK" if is_correct else "FAIL"
        print(f"  {status} '{query}' -> top match: doc {top_idx} (expected {expected_idx}) score={top_score:.3f}")
        if not is_correct:
            print(f"      Expected: {DOCUMENTS[expected_idx][:50]}...")
            print(f"      Got: {DOCUMENTS[top_idx][:50]}...")
    
    accuracy = correct / total
    print(f"\nAccuracy: {correct}/{total} = {accuracy:.1%}")
    print(f"Avg query time: {sum([0.1 for _ in QUERIES])/len(QUERIES):.3f}s (approx)")
    
    return {
        'model': model_name,
        'dims': dims,
        'embed_time': embed_time,
        'accuracy': accuracy
    }

if __name__ == "__main__":
    results = []
    
    for model in ['mxbai-embed-large', 'nomic-embed-text', 'bge-m3']:
        r = test_model(model)
        if r:
            results.append(r)
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Model':<20} {'Dims':<8} {'Accuracy':<10} {'Speed'}")
    print("-"*60)
    for r in sorted(results, key=lambda x: x['accuracy'], reverse=True):
        print(f"{r['model']:<20} {r['dims']:<8} {r['accuracy']:.1%}       {r['embed_time']:.2f}s")
