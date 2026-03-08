import jiwer
import re

def normalize_text(text: str) -> str:
    """
    We need to clean up the text a bit before comparing. 
    Mainly just ditching punctuation and making it all lowercase 
    so 'Hello' matches 'hello'.
    """
    text = text.lower()
    # Keeping it simple with regex
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Calculate Word Error Rate. 
    Returns 0.0 if perfect, and something like 0.1 if 10% of words are wrong.
    """
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    
    # Corner case: nothing to compare against
    if not ref_norm:
        return 1.0 if hyp_norm else 0.0
        
    return jiwer.wer(ref_norm, hyp_norm)
