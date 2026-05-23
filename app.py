import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory
from huggingface_hub import InferenceClient  # ✅ Modern Hugging Face client library
import base64

app = Flask(__name__)

# Load environment variables from .env file
load_dotenv()

# Get the API token from environment variables
API_TOKEN = os.getenv('HUGGINGFACE_API_TOKEN')

# ✅ FIXED: The old API_URL string is completely removed.
# We now initialize the official client router instead.
client = InferenceClient(token=API_TOKEN)

# In-memory storage for chat history
chat_history = []

@app.route('/')
def home():
    try:
        with open('index.html') as file:
            html_content = file.read()
        return html_content
    except FileNotFoundError:
        return "Error: index.html file not found in directory.", 404

@app.route('/style.css')
def css():
    return send_from_directory('.', 'style.css')

@app.route('/generate', methods=['POST'])
def generate():
    text = request.json.get('text', '').strip()
    if not text:
        return jsonify({"error": "Text input is required"})

    if not API_TOKEN:
        print("ERROR: HUGGINGFACE_API_TOKEN is missing from your local .env file!")
        return jsonify({"error": "Configuration error: HUGGINGFACE_API_TOKEN is missing."})

    print(f"Received text prompt: {text}")

    print("Sending request via Hugging Face Hub client...")
    try:
        # ✅ FIXED: Utilizing the stable text-to-image router format
        image = client.text_to_image(
            prompt=text,
            model="black-forest-labs/FLUX.1-schnell"
        )
        
        # Convert image memory block to base64 bytes for the browser
        import io
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        image_base64 = base64.b64encode(img_byte_arr).decode('utf-8')
        image_url = f"data:image/png;base64,{image_base64}"
        print("Image generated successfully!")

        # Add to chat history
        chat_history.append({"text": text, "image": image_url})
        return jsonify({"image": image_url})

    except Exception as e:
        print(f"Generation failed: {str(e)}")
        return jsonify({"error": f"Hugging Face Hub Client error: {str(e)}"})

if __name__ == '__main__':
    app.run(debug=True)
