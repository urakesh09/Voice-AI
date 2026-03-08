from models.llm_judge import OllamaJudge

# Grounding Check:
# We want to make sure the AI isn't just making things up (hallucinating).

class HallucinationMetric:
    def __init__(self, judge: OllamaJudge):
        self.judge = judge

    def is_hallucinated(self, reference: str, transcript: str) -> bool:
        """
        Checks if the transcript adds facts that weren't in the reference.
        Returns True/False.
        """
        prompt = f"""
        Does the 'Transcript' contain ANY information, facts, or names 
        that are NOT mentioned in the 'Reference'?
        
        Reference: "{reference}"
        Transcript: "{transcript}"
        
        If it adds new info, say "1". If it stays strictly to the reference, say "0".
        Only output the digit.
        """
        result = self.judge.get_score(prompt)
        return result == 1
