from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import re
import string
import base64
from nltk.corpus import stopwords
import os
import logging
from contextlib import asynccontextmanager
from datetime import datetime
import hashlib
from pathlib import Path
import email
from email import policy
from email.parser import BytesParser

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class Settings:
    MODEL_PATH = r"D:\GradProject\Email\model_artifacts\model.pkl"
    VECTORIZER_PATH = r"D:\GradProject\Email\model_artifacts\vectorizer.pkl"
    MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 10 * 1024 * 1024))  # 10MB
    ATTACHMENTS_DIR = os.getenv("ATTACHMENTS_DIR", "attachments")
    ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "*").split(",")
    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
    
settings = Settings()

class ImageInfo(BaseModel):
    filename: str
    encoded_image: str
    download_url: Optional[str] = None

class FileInfo(BaseModel):
    filename: str
    encoded_file: str
    download_url: Optional[str] = None

class PredictionResponse(BaseModel):
    prediction: str
    confidence: Optional[float] = None
    num_urls: int
    urls: List[str]
    num_images: int
    images: List[ImageInfo]
    num_files: int
    files: List[FileInfo]
    download_all_url: Optional[str] = None
    text_preview: str
    processed_at: str

class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    status: str
    model_loaded: bool
    vectorizer_loaded: bool
    timestamp: str

model = None
vectorizer = None
stop_words = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, vectorizer, stop_words
    
    logger.info("Starting application...")
    
    try:
        stop_words = set(stopwords.words('english'))
        logger.info("Loaded stopwords")
        
        if not os.path.exists(settings.MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {settings.MODEL_PATH}")
        if not os.path.exists(settings.VECTORIZER_PATH):
            raise FileNotFoundError(f"Vectorizer file not found: {settings.VECTORIZER_PATH}")
        
        import warnings
        warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
            
        model = joblib.load(settings.MODEL_PATH)
        vectorizer = joblib.load(settings.VECTORIZER_PATH)
        logger.info("Models loaded successfully")
        
        Path(settings.ATTACHMENTS_DIR).mkdir(parents=True, exist_ok=True)
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {str(e)}")
        raise
    
    yield
    
    logger.info("Shutting down application...")

app = FastAPI(
    title="Email Spam Detection API",
    description="Production-ready API for detecting spam emails using ML",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if settings.ALLOWED_HOSTS != ["*"]:
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.ALLOWED_HOSTS
    )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error occurred"}
    )

def validate_file_size(file_content: bytes) -> None:
    if len(file_content) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max size: {settings.MAX_FILE_SIZE / (1024*1024)}MB"
        )

def validate_file_type(filename: str) -> None:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Filename is required"
        )
    
    if not filename.lower().endswith('.eml'):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only .eml files are accepted. Please upload a valid email file."
        )

def sanitize_filename(filename: str) -> str:
    return re.sub(r'[^\w\s.-]', '', filename)

def extract_email(raw_email: str) -> str:
    try:
        msg = email.message_from_string(raw_email, policy=policy.default)
        
        extracted_text = ""
        
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_disposition = str(part.get("Content-Disposition", ""))
                
                if "attachment" in content_disposition:
                    continue
                
                # text/plain parts
                if content_type == "text/plain":
                    try:
                        payload = part.get_payload(decode=True)
                        if payload:
                            text = payload.decode('utf-8', errors='ignore')
                            extracted_text += text + "\n"
                    except Exception as e:
                        logger.warning(f"Error decoding part: {str(e)}")
                        continue
                
                # text/html parts if no plain text
                elif content_type == "text/html" and not extracted_text:
                    try:
                        payload = part.get_payload(decode=True)
                        if payload:
                            html_text = payload.decode('utf-8', errors='ignore')
                            # Simple HTML tag removal
                            text = re.sub(r'<[^>]+>', ' ', html_text)
                            extracted_text += text + "\n"
                    except Exception as e:
                        logger.warning(f"Error decoding HTML part: {str(e)}")
                        continue
        else:
            # Handle simple emails
            try:
                payload = msg.get_payload(decode=True)
                if payload:
                    extracted_text = payload.decode('utf-8', errors='ignore')
                else:
                    # try getting string payload
                    extracted_text = msg.get_payload()
            except Exception as e:
                logger.warning(f"Error decoding simple email: {str(e)}")
                extracted_text = str(msg.get_payload())
        
        # Fallback: try regex-based extraction if email library fails
        if not extracted_text or len(extracted_text.strip()) < 10:
            logger.info("Trying fallback regex extraction...")
            email_text = re.findall(
                r"Content-Type:\s*text/plain;[^\n\r]*[\r\n]+Content-Transfer-Encoding:\s*[^\n\r]+[\r\n]+([\s\S]*?)(?=\n--|\r--|$)",
                raw_email,
                re.DOTALL | re.IGNORECASE
            )
            extracted_text = ""
            for row in email_text:
                row = row.strip()
                try:
                    decoded_text = base64.b64decode(row).decode("utf-8", errors="ignore")
                except Exception:
                    decoded_text = row
                extracted_text += decoded_text + "\n"
        
        return extracted_text.strip()
        
    except Exception as e:
        logger.error(f"Error extracting email text: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to extract email content: {str(e)}"
        )

def extract_url(extracted_text: str) -> List[str]:
    try:
        urls = re.findall(r"(https?://[^\s]+|www\.[^\s]+)", extracted_text)
        return urls
    except Exception as e:
        logger.warning(f"Error extracting URLs: {str(e)}")
        return []

def extract_images(raw_email: str, save_dir: str = None) -> List[dict]:
    if save_dir is None:
        save_dir = os.path.join(settings.ATTACHMENTS_DIR, "extracted_images")
    
    try:
        os.makedirs(save_dir, exist_ok=True)
        extracted_img = []
        
        msg = email.message_from_string(raw_email, policy=policy.default)
        
        i = 1
        for part in msg.walk():
            content_type = part.get_content_type()
            
            if content_type.startswith('image/'):
                try:
                    filename = part.get_filename()
                    if not filename:
                        ext = content_type.split('/')[-1]
                        filename = f"image{i}.{ext}"
                    else:
                        filename = sanitize_filename(filename)
                    
                    payload = part.get_payload(decode=True)
                    if payload:
                        # Save image
                        file_path = os.path.join(save_dir, filename)
                        with open(file_path, "wb") as f:
                            f.write(payload)
                        
                        encoded_image = base64.b64encode(payload).decode('utf-8')
                        
                        extracted_img.append({
                            "filename": filename,
                            "encoded_image": encoded_image,
                            "path": str(file_path)
                        })
                        i += 1
                except Exception as e:
                    logger.warning(f"Failed to extract image {i}: {str(e)}")
                    continue
        
        # Fallback to regex method if no images found
        if not extracted_img:
            image_all_info = re.findall(
                r"Content-Type:\s*image\/[^\n\r]+[\s\S]*?(?=\n--|\r--|$)",
                raw_email,
                re.DOTALL | re.IGNORECASE,
            )
            
            for i, part in enumerate(image_all_info, start=1):
                split_image = re.search(r"\r?\n\s*\r?\n", part)
                if not split_image:
                    continue
                    
                split_index = split_image.start()
                header = part[:split_index].strip()
                encoded_image = part[split_image.end():].strip()
                
                img_name = re.search(r'filename=["\']([^"\']+)["\']', header, re.IGNORECASE)
                image_name = sanitize_filename(img_name.group(1)) if img_name else f"image{i}.png"
                
                encoded_image = re.sub(r'\s+', '', encoded_image)
                
                try:
                    image_bytes = base64.b64decode(encoded_image)
                    file_path = os.path.join(save_dir, image_name)
                    
                    with open(file_path, "wb") as f:
                        f.write(image_bytes)
                        
                    extracted_img.append({
                        "filename": image_name,
                        "encoded_image": encoded_image,
                        "path": str(file_path)
                    })
                except Exception as e:
                    logger.warning(f"Failed to decode image {i}: {str(e)}")
                    continue
                    
        return extracted_img
    except Exception as e:
        logger.error(f"Error extracting images: {str(e)}")
        return []

def extract_files(raw_email: str, save_dir: str = None) -> List[dict]:
    if save_dir is None:
        save_dir = os.path.join(settings.ATTACHMENTS_DIR, "extracted_files")
    
    try:
        os.makedirs(save_dir, exist_ok=True)
        extracted_files = []
        
        msg = email.message_from_string(raw_email, policy=policy.default)
        
        i = 1
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition", ""))
            
            # Skip images (handled by extract_images) and inline content that's not an attachment
            if content_type.startswith('image/'):
                continue
            
            # Check if it's an attachment - any part with attachment disposition or application/* content type
            is_attachment = "attachment" in content_disposition.lower()
            is_application = content_type.startswith('application/')
            has_filename = part.get_filename() is not None
            
            # Include if it's explicitly an attachment, or if it's an application type, or has a filename but isn't text/html/plain inline
            if is_attachment or is_application or (has_filename and content_type not in ['text/plain', 'text/html'] and 'inline' not in content_disposition.lower()):
                try:
                    filename = part.get_filename()
                    if not filename:
                        # Try to determine extension from content type
                        if '/' in content_type:
                            ext = content_type.split('/')[-1]
                            filename = f"file{i}.{ext}"
                        else:
                            filename = f"file{i}"
                    else:
                        filename = sanitize_filename(filename)
                    
                    payload = part.get_payload(decode=True)
                    if payload:
                        file_path = os.path.join(save_dir, filename)
                        with open(file_path, "wb") as f:
                            f.write(payload)
                        
                        # to base64 for response
                        encoded_file = base64.b64encode(payload).decode('utf-8')
                        
                        extracted_files.append({
                            "filename": filename,
                            "encoded_file": encoded_file,
                            "path": str(file_path)
                        })
                        i += 1
                except Exception as e:
                    logger.warning(f"Failed to extract file {i}: {str(e)}")
                    continue
        
        if not extracted_files:
            file_all_info = re.findall(
                r"Content-Type:\s*application\/[^\n\r]+[\s\S]*?(?=\r?\n--|\r?--|$)",
                raw_email,
                re.DOTALL | re.IGNORECASE,
            )
            
            for i, part in enumerate(file_all_info, start=1):
                split_file = re.search(r"\r?\n\s*\r?\n", part)
                if not split_file:
                    continue
                    
                split_index = split_file.start()
                header = part[:split_index].strip()
                encoded_file = part[split_file.end():].strip()
                
                file_name = re.search(r'filename=["\']([^"\']+)["\']', header, re.IGNORECASE)
                fileName = sanitize_filename(file_name.group(1)) if file_name else f"file{i}"
                
                encoded_file = re.sub(r'\s+', '', encoded_file)
                
                try:
                    file_bytes = base64.b64decode(encoded_file)
                    file_path = os.path.join(save_dir, fileName)
                    
                    with open(file_path, "wb") as f:
                        f.write(file_bytes)
                        
                    extracted_files.append({
                        "filename": fileName,
                        "encoded_file": encoded_file,
                        "path": str(file_path)
                    })
                except Exception as e:
                    logger.warning(f"Failed to decode file {i}: {str(e)}")
                    continue
                    
        return extracted_files
    except Exception as e:
        logger.error(f"Error extracting files: {str(e)}")
        return []

def clean_email(extracted_text: str) -> str:
    try:
        extracted_text = extracted_text.lower()
        extracted_text = re.sub(r'http\S+|www.\S+', '', extracted_text)
        extracted_text = extracted_text.translate(str.maketrans('', '', string.punctuation))
        extracted_text = re.sub(r'\d+', '', extracted_text)
        words = extracted_text.split()
        words = [w for w in words if w not in stop_words]
        email_clean = " ".join(words)
        return email_clean
    except Exception as e:
        logger.error(f"Error cleaning email: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to clean email text"
        )

@app.get("/", response_model=dict)
async def root():
    return {
        "message": "Email Spam Detection API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "download_all": "/download-all/{email_id}",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if model is not None and vectorizer is not None else "unhealthy",
        model_loaded=model is not None,
        vectorizer_loaded=vectorizer is not None,
        timestamp=datetime.utcnow().isoformat()
    )

@app.get("/download-all/{email_id}")
async def download_all_attachments(email_id: str):
    """
    Returns:
        ZIP file containing all attachments (images and files)
    """
    import zipfile
    import tempfile
    from fastapi.responses import FileResponse
    
    email_id = sanitize_filename(email_id)
    
    email_dir = Path(settings.ATTACHMENTS_DIR) / email_id
    
    if not email_dir.exists() or not email_dir.is_dir():
        logger.warning(f"Email directory not found: {email_dir}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Email attachments not found"
        )
    
    # Security check
    try:
        email_dir = email_dir.resolve()
        attachments_path = Path(settings.ATTACHMENTS_DIR).resolve()
        if not str(email_dir).startswith(str(attachments_path)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied"
            )
    except Exception as e:
        logger.error(f"Path resolution error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied"
        )
    
    # Collect all files
    all_files = []
    images_dir = email_dir / "images"
    files_dir = email_dir / "files"
    
    if images_dir.exists():
        all_files.extend(list(images_dir.glob("*")))
    if files_dir.exists():
        all_files.extend(list(files_dir.glob("*")))
    
    if not all_files:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No attachments found for this email"
        )
    
    # Create temporary ZIP file
    try:
        temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
        temp_zip_path = temp_zip.name
        temp_zip.close()
        
        with zipfile.ZipFile(temp_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file_path in all_files:
                if file_path.is_file():
                    # Determine the archive name (preserve folder structure)
                    if file_path.parent.name == "images":
                        arcname = f"images/{file_path.name}"
                    elif file_path.parent.name == "files":
                        arcname = f"files/{file_path.name}"
                    else:
                        arcname = file_path.name
                    
                    zipf.write(file_path, arcname=arcname)
        
        logger.info(f"Created ZIP with {len(all_files)} files for email_id: {email_id}")
        
        # Return the ZIP file
        return FileResponse(
            path=temp_zip_path,
            filename=f"attachments_{email_id}.zip",
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=attachments_{email_id}.zip"
            },
            background=None  # File will be deleted after response is sent
        )
        
    except Exception as e:
        logger.error(f"Error creating ZIP file: {str(e)}")
        # Clean up temp file if it exists
        if 'temp_zip_path' in locals() and os.path.exists(temp_zip_path):
            try:
                os.unlink(temp_zip_path)
            except:
                pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create ZIP file: {str(e)}"
        )

@app.post("/predict", response_model=PredictionResponse)
async def predict_email(file: UploadFile = File(..., description="Email file in .eml format")):
    if model is None or vectorizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    try:
        validate_file_type(file.filename)
        
        raw_text = await file.read()
        validate_file_size(raw_text)
        
        email_hash = hashlib.md5(raw_text).hexdigest()[:12]
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        email_dir = os.path.join(settings.ATTACHMENTS_DIR, f"{timestamp}_{email_hash}")
        
        # Decode email
        raw_email = raw_text.decode("utf-8", errors="ignore")
        
        extracted_text = extract_email(raw_email)
        
        logger.info(f"Extracted text length: {len(extracted_text)} characters")
        
        if not extracted_text or len(extracted_text.strip()) < 5:
            logger.warning(f"No sufficient text content found. Raw email preview: {raw_email[:500]}")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No text content found in email. Please ensure the file is a valid .eml format."
            )
        
        urls = extract_url(extracted_text)
        images = extract_images(raw_email, os.path.join(email_dir, "images"))
        files = extract_files(raw_email, os.path.join(email_dir, "files"))
        cleaned = clean_email(extracted_text)
        
        x = vectorizer.transform([cleaned])
        prediction = model.predict(x)[0]
        
        confidence = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(x)[0]
            confidence = float(max(proba))
        
        result = "Spam" if prediction == 1 else "Not Spam"
        
        logger.info(f"Prediction: {result}, URLs: {len(urls)}, Images: {len(images)}, Files: {len(files)}")
        
        email_id = f"{timestamp}_{email_hash}"
        
        download_all_url = None
        if images or files:
            download_all_url = f"/download-all/{email_id}"
        
        return PredictionResponse(
            prediction=result,
            confidence=confidence,
            num_urls=len(urls),
            urls=urls,
            num_images=len(images),
            images=[ImageInfo(
                filename=img["filename"],
                encoded_image=img["encoded_image"],
                download_url=f"/download/{email_id}/images/{img['filename']}"
            ) for img in images],
            num_files=len(files),
            files=[FileInfo(
                filename=f["filename"],
                encoded_file=f["encoded_file"],
                download_url=f"/download/{email_id}/files/{f['filename']}"
            ) for f in files],
            download_all_url=download_all_url,
            text_preview=cleaned[:300],
            processed_at=datetime.utcnow().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing email: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process email: {str(e)}"
        )
    finally:
        await file.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )