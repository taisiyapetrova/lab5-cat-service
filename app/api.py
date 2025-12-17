from flask import Flask, request, jsonify
import os
import time
from PIL import Image
import io
import base64

from app.db_utils import VectorDB, S3Storage
from app.ml_utils import embed_image

app = Flask(__name__)

DB_URL = os.getenv("DATABASE_URL")
S3_ENDPOINT = os.getenv("S3_ENDPOINT")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET")

db = VectorDB(DB_URL)
s3 = S3Storage(S3_ENDPOINT, S3_ACCESS_KEY, S3_SECRET_KEY, S3_BUCKET)

@app.route("/similar", methods=["POST"])
def similar():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        embedding = embed_image(image)
        results = db.find_similar(embedding, limit=5)
        
        response_data = []
        for res in results:
            img_id, distance = res
            # Скачиваем изображение из S3, чтобы вернуть его
            try:
                s3_img = s3.download_image(f"{img_id}.jpg")
                buffered = io.BytesIO()
                s3_img.save(buffered, format="JPEG")
                img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                response_data.append({
                    "id": img_id,
                    "distance": float(distance),
                    "image_base64": img_str
                })
            except Exception as e:
                response_data.append({"id": img_id, "distance": float(distance), "error": str(e)})

        return jsonify(response_data), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/upload", methods=["POST"])
def upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    try:
        # Генерируем ID на основе времени, чтобы не было дублей
        img_id = int(time.time() * 1000)
        object_name = f"{img_id}.jpg"
        
        # Сначала читаем картинку для эмбеддинга
        image = Image.open(file.stream).convert("RGB")
        embedding = embed_image(image)
        
        # Возвращаем стрим в начало для загрузки в S3
        file.stream.seek(0)
        s3.ensure_bucket_exists()
        s3.upload_image(file.stream, object_name)
        
        db.insert_image(embedding, img_id)
        
        return jsonify({"status": "ok", "id": img_id}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/stats", methods=["GET"])
def stats():
    try:
        count = db.count_rows()
        return jsonify({"count": count}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
