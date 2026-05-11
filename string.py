from sentence_transformers import SentenceTransformer, util
import re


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

def get_numbers(text):
    return set(re.findall(r'\d+', text))

def numerical_overlap(str1, str2):
    nums1 = get_numbers(str1)
    nums2 = get_numbers(str2)
    if not nums1 and not nums2: return 1.0 
    intersection = nums1.intersection(nums2)
    union = nums1.union(nums2)
    return len(intersection) / len(union)
