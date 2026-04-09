import os
from flask import Flask, request, jsonify
from llama_cpp import Llama

app = Flask(__name__)

# The model is now pre-downloaded by the Dockerfile
MODEL_PATH = "model.gguf"

# Load model (n_ctx=512 for RAM efficiency)
llm = Llama(model_path=MODEL_PATH, n_ctx=512, n_threads=1)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    prompt = data.get("prompt", "Hello")
    fmt_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    output = llm(fmt_prompt, max_tokens=100, stop=["<|im_end|>"])
    
    # Correct response path
    response_text = output["choices"][0]
    return jsonify({"response": response_text})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
