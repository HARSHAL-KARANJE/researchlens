# For converting to and from JSON
import json

# For sending HTTP requests (built into Python)
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


# Prompt in, answer out
def generate(prompt: str) -> str:
    # What we send to Ollama
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,  # get the whole answer at once
        "options": {
            "temperature": 0.1,  # low = factual, less random
            "num_ctx": 4096,  # max tokens the model can see
        },
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        # Long timeout, because a laptop CPU can be slow
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as e:
        # Ollama replied with an error, e.g. the model isn't downloaded
        message = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama error {e.code}: {message}") from e
    except urllib.error.URLError as e:
        # Nothing answered at all
        raise RuntimeError("Can't reach Ollama. Is it installed and running?") from e

    # The generated text is in the "response" field
    return data["response"].strip()


# Quick test, runs only when executed directly
if __name__ == "__main__":
    print(generate("Explain what an LLM is in one sentence."))
