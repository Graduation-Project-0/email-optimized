# Email Spam Detection API

A production-ready REST API for detecting spam emails using machine learning. This API processes `.eml` email files and provides spam detection predictions along with extracted content including URLs, images, and file attachments.

## Features

- **Spam Detection**: ML-powered spam classification for email files
- **Content Extraction**: Automatically extracts URLs, images, and file attachments from emails
- **Base64 Encoded Attachments**: Returns all attachments as base64-encoded strings in the response
- **Attachment Downloads**: Download individual attachments or all attachments as a ZIP file
- **Health Monitoring**: Health check endpoint for service status
- **CORS Support**: Configurable CORS middleware for cross-origin requests
- **Security**: File size validation, filename sanitization, and path traversal protection

## Requirements

- Python 3.7+
- Machine learning model files (`model.pkl` and `vectorizer.pkl`)
- NLTK stopwords corpus

## Installation

1. Install dependencies:
```bash
pip install fastapi uvicorn joblib nltk python-multipart
```

2. Download NLTK stopwords:
```python
import nltk
nltk.download('stopwords')
```

3. Ensure model files are present:
   - `model_artifacts/model.pkl`
   - `model_artifacts/vectorizer.pkl`

## Configuration

The API can be configured using environment variables:

- `MAX_FILE_SIZE`: Maximum file size in bytes (default: 10MB)
- `ATTACHMENTS_DIR`: Directory for storing attachments (default: "attachments")
- `ALLOWED_HOSTS`: Comma-separated list of allowed hosts (default: "*")
- `CORS_ORIGINS`: Comma-separated list of CORS origins (default: "*")

## Running the API

```bash
python app.py
```

Or using uvicorn directly:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## API Endpoints

### 1. Root Endpoint

**GET** `/`

Returns basic API information and available endpoints.

**Response:**
```json
{
  "message": "Email Spam Detection API",
  "version": "1.0.0",
  "endpoints": {
    "health": "/health",
    "predict": "/predict",
    "download_all": "/download-all/{email_id}",
    "docs": "/docs"
  }
}
```

**Example:**
```bash
curl http://localhost:8000/
```

---

### 2. Health Check

**GET** `/health`

Checks the health status of the API and verifies that the ML model and vectorizer are loaded.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "vectorizer_loaded": true,
  "timestamp": "2024-01-15T10:30:00.000000"
}
```

**Status Codes:**
- `200 OK`: Service is healthy
- Returns `"status": "unhealthy"` if model or vectorizer is not loaded

**Example:**
```bash
curl http://localhost:8000/health
```

---

### 3. Predict Email (Spam Detection)

**POST** `/predict`

Main endpoint for spam detection. Uploads an `.eml` file and returns spam prediction along with extracted content.

**Request:**
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`
- **Body**: Form data with `file` field containing the `.eml` file

**Parameters:**
- `file` (required): Email file in `.eml` format

**Response:**
```json
{
  "prediction": "Spam" | "Not Spam",
  "confidence": 0.95,
  "num_urls": 3,
  "urls": [
    "https://example.com",
    "www.example.org"
  ],
  "num_images": 2,
  "images": [
    {
      "filename": "image1.png",
      "encoded_image": "iVBORw0KGgoAAAANSUhEUgAA...",
      "download_url": "/download/20240115_103000_abc123/images/image1.png"
    }
  ],
  "num_files": 1,
  "files": [
    {
      "filename": "document.pdf",
      "encoded_file": "JVBERi0xLjQKJeLjz9MKMy...",
      "download_url": "/download/20240115_103000_abc123/files/document.pdf"
    }
  ],
  "download_all_url": "/download-all/20240115_103000_abc123",
  "text_preview": "cleaned email text preview...",
  "processed_at": "2024-01-15T10:30:00.000000"
}
```

**Response Fields:**
- `prediction`: Classification result ("Spam" or "Not Spam")
- `confidence`: Prediction confidence score (0.0 to 1.0), if available
- `num_urls`: Number of URLs found in the email
- `urls`: List of extracted URLs
- `num_images`: Number of images found
- `images`: Array of image objects with:
  - `filename`: Image filename
  - `encoded_image`: Base64-encoded image data (ready to use - decode to get the image)
  - `download_url`: URL to download the image (if individual download endpoint is available)
- `num_files`: Number of file attachments found
- `files`: Array of file objects with:
  - `filename`: File filename
  - `encoded_file`: Base64-encoded file data (ready to use - decode to get the file)
  - `download_url`: URL to download the file (if individual download endpoint is available)
- `download_all_url`: URL to download all attachments as ZIP (null if no attachments)
- `text_preview`: Preview of cleaned email text (first 300 characters)
- `processed_at`: ISO timestamp of when the email was processed

**Status Codes:**
- `200 OK`: Successful prediction
- `400 Bad Request`: Invalid file format or missing file
- `413 Payload Too Large`: File exceeds maximum size
- `422 Unprocessable Entity`: Invalid email format or no text content found
- `503 Service Unavailable`: Model not loaded

**Example using curl:**
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@email.eml"
```

**Example using Python:**
```python
import requests

with open('email.eml', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/predict',
        files={'file': f}
    )
    result = response.json()
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']}")
```

---

### 4. Download All Attachments

**GET** `/download-all/{email_id}`

Downloads all attachments (images and files) from a processed email as a ZIP file.

**Path Parameters:**
- `email_id` (required): Unique email identifier (format: `timestamp_hash`)

**Response:**
- **Content-Type**: `application/zip`
- **Content-Disposition**: `attachment; filename=attachments_{email_id}.zip`
- **Body**: ZIP file containing all attachments

**Status Codes:**
- `200 OK`: ZIP file successfully created and returned
- `404 Not Found`: Email directory or attachments not found
- `403 Forbidden`: Access denied (path traversal protection)

**Example:**
```bash
curl -O http://localhost:8000/download-all/20240115_103000_abc123
```

**Note:** The `email_id` is returned in the `/predict` endpoint response as part of the `download_all_url` field.

---

### 5. API Documentation

**GET** `/docs`

Interactive API documentation (Swagger UI) automatically generated by FastAPI.

**GET** `/redoc`

Alternative API documentation (ReDoc) automatically generated by FastAPI.

**Example:**
Open `http://localhost:8000/docs` in your browser to view the interactive API documentation.

---

## Response Models

### ImageInfo
```json
{
  "filename": "string",
  "encoded_image": "string (base64)",
  "download_url": "string (optional)"
}
```

### FileInfo
```json
{
  "filename": "string",
  "encoded_file": "string (base64)",
  "download_url": "string (optional)"
}
```

### PredictionResponse
```json
{
  "prediction": "string",
  "confidence": "number (optional)",
  "num_urls": "integer",
  "urls": ["string"],
  "num_images": "integer",
  "images": [ImageInfo],
  "num_files": "integer",
  "files": [FileInfo],
  "download_all_url": "string (optional)",
  "text_preview": "string",
  "processed_at": "string (ISO timestamp)"
}
```

## Error Handling

The API returns standard HTTP status codes:

- `400 Bad Request`: Invalid request parameters
- `403 Forbidden`: Access denied (security check failed)
- `404 Not Found`: Resource not found
- `413 Payload Too Large`: File exceeds maximum size limit
- `422 Unprocessable Entity`: Invalid file format or content
- `500 Internal Server Error`: Server error during processing
- `503 Service Unavailable`: Model not loaded

Error responses follow this format:
```json
{
  "detail": "Error message description"
}
```

## Security Features

1. **File Size Validation**: Maximum file size limit (default 10MB)
2. **File Type Validation**: Only `.eml` files are accepted
3. **Filename Sanitization**: Removes potentially dangerous characters
4. **Path Traversal Protection**: Prevents directory traversal attacks
5. **CORS Configuration**: Configurable cross-origin resource sharing
6. **Trusted Host Middleware**: Optional host validation

## Logging

The API logs all operations to:
- **File**: `app.log`
- **Console**: Standard output

Log levels include INFO, WARNING, and ERROR with timestamps and detailed error information.

## Using Base64 Encoded Attachments

All attachments (images and files) are automatically extracted and returned as base64-encoded strings in the `/predict` response. You can use these directly without making additional download requests.

**Example - Decoding an image in Python:**
```python
import base64
from io import BytesIO
from PIL import Image

# Get the base64 string from the API response
encoded_image = result['images'][0]['encoded_image']

# Decode the base64 string
image_data = base64.b64decode(encoded_image)

# Use the image
image = Image.open(BytesIO(image_data))
image.show()
```

**Example - Decoding a file in Python:**
```python
import base64

# Get the base64 string from the API response
encoded_file = result['files'][0]['encoded_file']

# Decode the base64 string
file_data = base64.b64decode(encoded_file)

# Save or use the file
with open('downloaded_file.pdf', 'wb') as f:
    f.write(file_data)
```

**Example - Decoding in JavaScript:**
```javascript
// Get the base64 string from the API response
const encodedImage = result.images[0].encoded_image;

// Convert to blob
const byteCharacters = atob(encodedImage);
const byteNumbers = new Array(byteCharacters.length);
for (let i = 0; i < byteCharacters.length; i++) {
    byteNumbers[i] = byteCharacters.charCodeAt(i);
}
const byteArray = new Uint8Array(byteNumbers);
const blob = new Blob([byteArray], {type: 'image/png'});

// Use the blob (e.g., create image element)
const imageUrl = URL.createObjectURL(blob);
const img = document.createElement('img');
img.src = imageUrl;
document.body.appendChild(img);
```

## Notes

- All attachments are automatically extracted and encoded as base64 strings in the `/predict` response
- Attachments are also saved to disk for download endpoints
- The `email_id` format is `{timestamp}_{hash}` where timestamp is `YYYYMMDD_HHMMSS` and hash is the first 12 characters of the MD5 hash of the email content
- Images and files are stored separately in `images/` and `files/` subdirectories under each email's directory
- The API uses NLTK stopwords for text cleaning and preprocessing
