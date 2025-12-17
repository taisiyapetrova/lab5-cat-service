import os
import sys
from pathlib import Path
from tqdm import tqdm
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from app.ml_utils import embed_image
from app.db_utils import VectorDB, S3Storage

DATABASE_URL = os.getenv("DATABASE_URL")
S3_ENDPOINT = os.getenv("S3_ENDPOINT")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET")
DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "cat_images"))

def init_dataset():
    data_dir = Path(DATA_DIR)
    
    image_extensions = {'.jpg', '.jpeg', '.png'}
    image_files = sorted([
        f for f in data_dir.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ])
    
    if not image_files:
        print("No images found in data directory")
        return False
    
    print("Waiting for services to start...")
    time.sleep(5) 

    db = VectorDB(DATABASE_URL)
    s3 = S3Storage(S3_ENDPOINT, S3_ACCESS_KEY, S3_SECRET_KEY, S3_BUCKET)
    
    db.connect()
    db.init_table()
    s3.ensure_bucket_exists()
    
    for img_id, image_path in enumerate(tqdm(image_files, desc="Loading images", unit="img")):
        try:
            # S3 upload
            object_name = f"{img_id}.jpg"
            s3.upload_image(str(image_path), object_name)

            # DB insert
            embedding = embed_image(str(image_path), device="cpu")
            db.insert_image(embedding, img_id)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    
    db.close()
    return True

if __name__ == "__main__":
    success = init_dataset()
    sys.exit(0 if success else 1)
