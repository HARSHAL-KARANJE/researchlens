# For converting to and from JSON
import json

# For sending HTTP requests (built into Python)
import urllib.error
import urllib.request


from config.settings import LLM_MODEL, LLM_NUM_CTX, LLM_TEMPERATURE, LLM_TIMEOUT
from config.settings import LLM_SCHEMA_MAX_TOKENS
from config.settings import OLLAMA_URL  # noqa: F401  (re-exported for api/routes.py)

MODEL_NAME = LLM_MODEL

# How many LLM calls this process has made (the pipeline reports calls per question)
calls = 0


# Prompt in, answer out
# schema: optional JSON schema. Ollama then constrains the output to JSON of that shape
# (structured outputs); the caller still validates it, a small model can get values wrong
def generate(prompt: str, schema: dict | None = None) -> str:
    global calls
    calls += 1
    # What we send to Ollama
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,  # get the whole answer at once
        "options": {
            "temperature": LLM_TEMPERATURE,  # low = factual, less random
            "num_ctx": LLM_NUM_CTX,  # max tokens the model can see
        },
    }
    if schema is not None:
        payload["format"] = schema
        payload["options"]["temperature"] = 0.0
        # A small model can loop inside a schema (the same item again and again): cap the
        # output, so the call ends; cut-off JSON is invalid and the caller retries
        payload["options"]["num_predict"] = LLM_SCHEMA_MAX_TOKENS

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        # Long timeout, because a laptop CPU can be slow
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as e:
        # Ollama replied with an error, e.g. the model isn't downloaded
        message = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama error {e.code}: {message}") from e
    except urllib.error.URLError as e:
        # Nothing answered at all
        raise RuntimeError("Can't reach Ollama. Is it installed and running?") from e
    except TimeoutError as e:
        # Connected, but no answer within the timeout (a read timeout is not a URLError)
        raise RuntimeError(f"Ollama did not answer within {LLM_TIMEOUT} s") from e

    # The generated text is in the "response" field
    return data["response"].strip()


# Quick test, runs only when executed directly
if __name__ == "__main__":
    print(generate("Explain what an LLM is in one sentence."))
