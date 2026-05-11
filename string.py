from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

def get_similarity(string1: str, string2: str) -> float:
    """
    Takes two strings and returns their semantic cosine similarity score.
    A score of 1.0 means exactly the same meaning; closer to 0 means unrelated.
    """
    embedding1 = model.encode(string1, convert_to_tensor=True)
    embedding2 = model.encode(string2, convert_to_tensor=True)
    
    similarity_tensor = util.cos_sim(embedding1, embedding2)
    
    return similarity_tensor.item()

if __name__ == "__main__":
    text_a = "The cat sits outside on the porch."
    text_b = "A feline is resting outdoors."
    text_c = "I need to go buy some groceries."
    
    score_ab = get_similarity(text_a, text_b)
    score_ac = get_similarity(text_a, text_c)
    
    print(f"Similarity (A & B): {score_ab:.4f}")
    print(f"Similarity (A & C): {score_ac:.4f}")