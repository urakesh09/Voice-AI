import requests
import json
import logging

logger = logging.getLogger(__name__)

class OllamaJudge:
    """
    This is our connector for Ollama. 
    We use it as the 'brain' to score semantic similarity.
    """
    def __init__(self, model="phi3", base_url="http://localhost:11434"):
        self.model = model
        self.base_url = f"{base_url}/api/generate"

    def query(self, prompt: str) -> str:
        """
        Send a prompt to Ollama with strict deterministic settings.
        Note: We use seed 42 and temp 0 to keep scores consistent.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "seed": 42 # The answer to life, the universe, and everything.
            }
        }
        
        try:
            # Note: We increased timeout to 120s for older/lighter Macs
            response = requests.post(self.base_url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.exceptions.RequestException as e:
            logger.warning(f"Could not reach Ollama. Is it running? {e}")
            return "ERROR"

    def get_score(self, prompt: str) -> int:
        """
        Tries to grab the first number it sees in the LLM response.
        """
        response = self.query(prompt)
        
        # Simple digit extraction
        for char in response:
            if char.isdigit():
                return int(char)
        return -1
