from beam import endpoint, Image
import json
import time  
import tempfile
import os
from io import BytesIO
from PIL import Image as PILImage
import base64
from speciesnet import DEFAULT_MODEL, SpeciesNet, SUPPORTED_MODELS

# Global model variable
model = None

def print_predictions(predictions_dict: dict) -> None:
    """Helper function to print predictions (from original code)"""
    print("Predictions:")
    for prediction in predictions_dict["predictions"]:
        print(prediction["filepath"], "=>", prediction["prediction"])

def convert_to_unnormalized_detections(detections, image_width, image_height):
    """
    Convert normalized detections to unnormalized format.
    
    Args:
        detections: List of detection dictionaries with normalized bbox [x_center, y_center, width, height]
        image_width: Width of the image in pixels
        image_height: Height of the image in pixels
    
    Returns:
        List of detection dictionaries with unnormalized bbox {top, left, width, height}
    """
    unnormalized_detections = []
    
    for detection in detections:
        # Copy all fields from original detection
        unnormalized_detection = detection.copy()
        
        # Get normalized bbox [x_center, y_center, width, height]
        x_center_norm, y_center_norm, width_norm, height_norm = detection["bbox"]
        
        # Convert to pixel coordinates
        width_pixels = width_norm * image_width
        height_pixels = height_norm * image_height
        
        # Calculate top-left corner from center
        left = (x_center_norm * image_width) 
        top = (y_center_norm * image_height)

        # Replace bbox with unnormalized format
        unnormalized_detection["bbox"] = {
            "top": int(top),
            "left": int(left),
            "width": int(width_pixels),
            "height": int(height_pixels)
        }
        
        unnormalized_detections.append(unnormalized_detection)
    
    return unnormalized_detections

def load_model():
    """Initialize the SpeciesNet model"""
    global model
    if model is None:
        print("Default SpeciesNet model:", DEFAULT_MODEL)
        print("Supported SpeciesNet models:", SUPPORTED_MODELS)
        print("Loading SpeciesNet model...")
        model = SpeciesNet(DEFAULT_MODEL)
        print("Model loaded successfully!")

@endpoint(
    name="speciesnet-inference",
    cpu=2,
    memory="8Gi",
    gpu="T4",
    image=Image().add_python_packages(["speciesnet", "pillow", "matplotlib", "IPython"])
)
def predict(**inputs):
    """
    Main inference endpoint - mirrors your original Gradio inference function
    
    Expects inputs:
    - image: base64 encoded image string 
    - country: optional country code (defaults to "VNM")
    """
    global model
    
    # Load model if not already loaded
    load_model()
    
    try:
        # Get inputs
        image_b64 = inputs.get("image")
        country = inputs.get("country", "VNM")
        
        if not image_b64:
            return {"error": "No image provided in request"}
            
        # Decode base64 image
        image_data = base64.b64decode(image_b64)
        image = PILImage.open(BytesIO(image_data))
        
        # Get image dimensions for unnormalization
        image_width, image_height = image.size
        
        # Save image to temporary file (matching original logic)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_file:
            filepath = temp_file.name
            image.save(filepath, format="JPEG")
        
        try:
            # Run inference - exact same logic as original
            start_time = time.time()
            predictions_dict = model.predict(
                instances_dict={
                    "instances": [
                        {
                            "filepath": filepath,
                            "country": country,
                        }
                    ]
                }
            )
            end_time = time.time()
            execution_time = end_time - start_time
            
            print(f"Execution time: {execution_time} seconds")
            print_predictions(predictions_dict)
            
            # Add unnormalized detections to each prediction if detections exist
            if "predictions" in predictions_dict:
                for prediction in predictions_dict["predictions"]:
                    if "detections" in prediction and prediction["detections"]:
                        prediction["unnormalized_detections"] = convert_to_unnormalized_detections(
                            prediction["detections"], 
                            image_width, 
                            image_height
                        )
            
            # Add execution time to response
            predictions_dict["execution_time"] = execution_time
            
            return predictions_dict
            
        finally:
            # Clean up temporary file
            if os.path.exists(filepath):
                os.unlink(filepath)
                
    except Exception as e:
        error_msg = f"Inference error: {str(e)}"
        print(error_msg)
        return {"error": error_msg}

@endpoint(
    name="health-check",
    cpu=1,
    memory="1Gi"
)
def health():
    """Health check endpoint"""
    global model
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "default_model": DEFAULT_MODEL,
        "supported_models": SUPPORTED_MODELS
    }


