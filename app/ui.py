import gradio as gr
import requests
import os
from PIL import Image
import io
import base64

API_URL = os.getenv("API_URL", "http://api:5000")
UI_PORT = int(os.getenv("UI_PORT", 7860))

def find_similar_cats(image):
    if image is None:
        return []
    
    # Конвертируем numpy array (от Gradio) в байты
    img_pil = Image.fromarray(image)
    buf = io.BytesIO()
    img_pil.save(buf, format='JPEG')
    buf.seek(0)
    
    files = {'file': ('image.jpg', buf, 'image/jpeg')}
    try:
        response = requests.post(f"{API_URL}/similar", files=files)
        if response.status_code == 200:
            data = response.json()
            result_images = []
            for item in data:
                if 'image_base64' in item:
                    img_data = base64.b64decode(item['image_base64'])
                    img = Image.open(io.BytesIO(img_data))
                    result_images.append((img, f"Dist: {item['distance']:.4f}"))
            return result_images
        else:
            return []
    except Exception as e:
        print(f"Error: {e}")
        return []

def upload_cat(image):
    if image is None:
        return "No image provided"
        
    img_pil = Image.fromarray(image)
    buf = io.BytesIO()
    img_pil.save(buf, format='JPEG')
    buf.seek(0)
    
    files = {'file': ('upload.jpg', buf, 'image/jpeg')}
    try:
        response = requests.post(f"{API_URL}/upload", files=files)
        if response.status_code == 201:
            return "Success! Cat uploaded."
        else:
            return f"Error: {response.text}"
    except Exception as e:
        return f"Connection error: {e}"

with gr.Blocks() as demo:
    gr.Markdown("# Cat Similarity Search 🐱")
    
    with gr.Tab("Find Similar"):
        with gr.Row():
            in_image = gr.Image(label="Upload your cat")
            out_gallery = gr.Gallery(label="Similar cats")
        btn_find = gr.Button("Find")
        btn_find.click(fn=find_similar_cats, inputs=in_image, outputs=out_gallery)
        
    with gr.Tab("Upload New"):
        in_upload = gr.Image(label="New cat image")
        out_status = gr.Textbox(label="Status")
        btn_upload = gr.Button("Upload")
        btn_upload.click(fn=upload_cat, inputs=in_upload, outputs=out_status)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=UI_PORT)
