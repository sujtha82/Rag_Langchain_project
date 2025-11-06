from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def main():
    # Get embeddings for words using sentence-transformers (free)
    model = SentenceTransformer('all-MiniLM-L6-v2')  # This is a lightweight, fast model
    
    # Example words to compare
    words = ["apple", "orange"]
    vectors = model.encode(words, convert_to_tensor=False)
    
    # Print vectors
    for word, vector in zip(words, vectors):
        print(f"\nVector for '{word}': {vector}")
        print(f"Vector length: {len(vector)}")
    
    # Calculate similarity
    similarity = cosine_similarity([vectors[0]], [vectors[1]])[0][0]
    print(f"\nCosine similarity between '{words[0]}' and '{words[1]}': {similarity:.4f}")

if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()