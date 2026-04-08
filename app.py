import os
import requests
from flask import Flask, request, jsonify
from llama_cpp import Llama

app = Flask(__name__)

# 1. FIXED URL: Direct link to the 271MB Q4_K_M file
MODEL_URL = "https://huggingface.co/QuantFactory/SmolLM-360M-Instruct-GGUF/resolve/main/SmolLM-360M-Instruct.Q4_K_M.gguf?download=true"
MODEL_PATH = "model.gguf"

if not os.path.exists(MODEL_PATH):
    print("Downloading model... this will take a few minutes...")
    with requests.get(MODEL_URL, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        with open(MODEL_PATH, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    
    # SAFETY CHECK: Ensure it's a model, not a webpage
    with open(MODEL_PATH, 'rb') as f:
        if f.read(4) != b'GGUF':
            os.remove(MODEL_PATH) # Delete the bad file
            raise ValueError("CRITICAL ERROR: Downloaded HTML instead of a model. Check your MODEL_URL!")
    print("Download complete and verified!")

# 2. Optimized for Render Free Tier (512MB RAM)
llm = Llama(model_path=MODEL_PATH, n_ctx=512, n_threads=1)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    prompt = data.get("prompt", "Hello")
    fmt_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    
    output = llm(fmt_prompt, max_tokens=100, stop=["<|im_end|>"])
    
    # 3. FIXED: Correct way to access text in the dictionary
    response_text = output["choices"][0]
    
    return jsonify({"response": response_text})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
