# src/llm.py
import requests

class OllamaLLM:
    def __init__(self, model_name="llama3.2:1b", base_url="http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url

    def generate(self, prompt: str, temperature: float = 0, top_p: float = 1.0, top_k: int = 40) -> str:
        """
        Send prompt to Ollama and return response text.
        Parameters:
        - temperature: randomness (0 = deterministic, higher = more creative)
        - top_p: nucleus sampling
        - top_k: limits the set of candidate tokens
        """
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
            }
        }

        response = requests.post(url, json=payload)
        if response.status_code == 200:
            return response.json().get("response", "").strip()
        else:
            raise Exception(f"Ollama API Error: {response.text}")
