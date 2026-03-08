from models.llm_judge import OllamaJudge

# Developer Note: 
# Using a scale of 1-5 for semantic similarity usually works better than 1-10 
# as it forces the LLM to be more decisive.

class SemanticSimilarityMetric:
    def __init__(self, judge: OllamaJudge):
        self.judge = judge

    def score(self, reference: str, transcript: str) -> int:
        """
        Hey LLM, how close are these two in meaning?
        1 = Totally different, 5 = Basically the same thing.
        """
        prompt = f"""
        Act as a strict linguistic judge.
        Compare these two sentences for semantic meaning:
        
        Ref: "{reference}"
        Transcript: "{transcript}"
        
        On a scale of 1 to 5, how similar are they in meaning?
        (5 is perfect, 1 is unrelated).
        Give me ONLY the number.
        """
        return self.judge.get_score(prompt)
