# A Basic Text Recognition model(model_reg.py)

A computer vision pipeline that performs **text recognition** and also  **object recognition** on images. This script supports two switchable modes to recognize and extract information from images.

## What It Does

### Text Recognition (OCR Mode)
Recognizes and extracts written text from images using optical character recognition:
- Image preprocessing (grayscale conversion, blur, thresholding)
- Morphological operations for text enhancement
- Tesseract OCR engine for character recognition
- Outputs recognized text to the console

### Object Recognition (Detection Mode)
Recognizes and locates objects in images using a deep learning model:
- Identifies 20 different object classes (person, car, dog, chair, etc.)
- Localizes detected objects with bounding boxes
- Filters results by confidence score (80% threshold)
- Visualizes results with labeled boxes on the image

## How to Use

### Step 1: Choose Recognition Mode
Open the script and set the `MODE` variable:
```python
MODE = "ocr"      # To recognize text
# or
MODE = "object"   # To recognize objects
```

### Step 2: Set Your Image
Update the `image_path` variable with your image file:
```python
image_path = "sample_input.jpg"
```

### Step 3: Run the Script
```bash
python model_reg.py
```

## Requirements

### Core Libraries
- `cv2` (OpenCV) - Image processing
- `pytesseract` - Text recognition interface
- `numpy` - Numerical operations

### External Dependencies
- **Tesseract OCR** - Required for text recognition mode (install separately)
- **MobileNet Model Files** (for object recognition):
  - `deploy.prototxt`
  - `mobilenet_iter_73000.caffemodel`

## Output

**Text Recognition Mode**: 
- Recognized text printed to console
- Processed image displayed

**Object Recognition Mode**: 
- Image with bounding boxes and confidence labels displayed
- Multiple objects can be recognized in a single image

