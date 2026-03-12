from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama

app = FastAPI()

# 1. Setup CORS so React can talk to this API
# If you used Vite for React, change 3000 to 5173
origins = [
    "http://localhost:3000",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Define the Data Model
class MorseRequest(BaseModel):
    raw_morse: str

# name of the Ollama model we expect to call (adjust if you pull a different tag)
MODEL_NAME = "gemma3:4b"


@app.post("/translate")
async def translate_morse(request: MorseRequest):
    if not request.raw_morse.strip():
        return {"translated_text": "No Morse code received."}

    try:
        # 3. Call Local Ollama model
        # The prompt tells the LLM to behave specifically as a translator
        prompt = (
            f"You are a Morse code translator. "
            f"Translate the following dots and dashes into a clear English sentence. "
            f"Ignore minor timing mistakes. Output ONLY the translated text.\n\n"
            f"Morse: {request.raw_morse}\n"
            f"English:"
        )

        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{'role': 'user', 'content': prompt}]
        )

        return {"translated_text": response['message']['content'].strip()}

    except ollama.ResponseError as e:
        # Model missing or unavailable
        msg = str(e)
        if "not found" in msg.lower():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Ollama model '{MODEL_NAME}' not found. "
                    "Please run `ollama pull <model>` locally or adjust MODEL_NAME in the code."
                )
            )
        raise HTTPException(status_code=500, detail=msg)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import os
    import uvicorn

    # Allow the port to be overridden via environment variable (useful if 8000 is taken).
    port = int(os.environ.get("PORT", 8000))
    # warn if model is not available
    try:
        # `list()` returns a ListResponse with a .models attribute containing model objects
        res = ollama.list()
        available = [m.model for m in res.models]
        if MODEL_NAME not in available:
            print(f"WARNING: Ollama model '{MODEL_NAME}' not found. "
                  "Run `ollama pull <model>` to download or change MODEL_NAME.")
    except Exception as e:
        print(f"Could not query ollama models: {e}")
    print(f"Starting FastAPI app on port {port} (CORS allowed from localhost:3000/5173)")

    try:
        uvicorn.run(app, host="0.0.0.0", port=port)
    except Exception as e:
        # Commonly this means the port is already in use.
        print(f"Failed to start server: {e}")
        raise