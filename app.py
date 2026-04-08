import os
import requests
from flask import Flask, request, jsonify
from llama_cpp import Llama

app = Flask(__name__)

# 1. FIXED: Correct direct link to the 4-bit quantized SmolLM model
MODEL_URL = "https://huggingface.co/QuantFactory/SmolLM-360M-Instruct-GGUF"
MODEL_PATH = "model.gguf"

# Download model if it doesn't exist (Render filesystem is ephemeral)
if not os.path.exists(MODEL_PATH):
    print("Downloading model... this takes a minute...")
    # Using stream=True is safer for Render's small memory during download
    with requests.get(MODEL_URL, stream=True) as r:
        r.raise_for_status()
        with open(MODEL_PATH, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print("Download complete.")

# 2. Load model (n_ctx=512 is vital to stay under 512MB RAM)
llm = Llama(model_path=MODEL_PATH, n_ctx=512, n_threads=1)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    prompt = data.get("prompt", "Hello")
    
    # Format for SmolLM Instruct
    fmt_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    
    # Generate response
    output = llm(fmt_prompt, max_tokens=100, stop=["<|im_end|>"])
    
    # 2. FIXED: Correct path to the text in the response dictionary
    response_text = output["choices"][0]
    
    return jsonify({"response": response_text})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
