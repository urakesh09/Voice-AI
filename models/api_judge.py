import requests
import logging

logger = logging.getLogger(__name__)

class APIJudge:
    """
    Alternative judge for people who can't run Ollama locally.
    Supports OpenAI, Groq, or any OpenAI-compatible API.
    """
    def __init__(self, api_key: str, model="gpt-3.5-turbo", base_url="https://api.openai.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = f"{base_url.rstrip('/')}/chat/completions"

    def query(self, prompt: str) -> str:
        """
        Sends the scoring prompt to a hosted API.
        """
        if not self.api_key:
            return "ERROR: Missing API Key"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a deterministic scoring assistant. Output only numbers and no conversational text."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.0
        }
        
        try:
            response = requests.post(self.base_url, json=payload, headers=headers, timeout=15)
            response.raise_for_status()
            data = response.json()
            return data['choices'][0]['message']['content'].strip()
        except Exception as e:
            logger.error(f"API Judge failed: {e}")
            return "ERROR"

    def get_score(self, prompt: str) -> int:
        """
        Same logic as the Ollama judge - get the first digit.
        """
        response = self.query(prompt)
        for char in response:
            if char.isdigit():
                return int(char)
        return -1
