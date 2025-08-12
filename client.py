import requests
import base64
import json
from PIL import Image
from io import BytesIO

def encode_image_to_base64(image_path):
    """Convert image file to base64 string"""
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
    return encoded_string

def encode_pil_image_to_base64(pil_image):
    """Convert PIL Image to base64 string"""
    buffer = BytesIO()
    pil_image.save(buffer, format="JPEG")
    encoded_string = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return encoded_string

def test_local_endpoint(image_path, country="VNM"):
    """Test the local Beam endpoint"""
    # This URL will be provided after deployment
    url = "YOUR_BEAM_ENDPOINT_URL/predict"  # Replace with actual URL after deployment
    
    # Encode image
    if isinstance(image_path, str):
        image_b64 = encode_image_to_base64(image_path)
    else:  # Assume it's a PIL Image
        image_b64 = encode_pil_image_to_base64(image_path)
    
    # Prepare payload
    payload = {
        "image": image_b64,
        "country": country
    }
    
    # Make request
    headers = {"Content-Type": "application/json"}
    response = requests.post(url, json=payload, headers=headers)
    
    if response.status_code == 200:
        result = response.json()
        print("Prediction successful!")
        print(f"Execution time: {result.get('execution_time', 'N/A')} seconds")
        print("Predictions:")
        for prediction in result.get("predictions", []):
            print(f"  {prediction.get('filepath')} => {prediction.get('prediction')}")
        return result
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

def health_check():
    """Check if the service is healthy"""
    url = "YOUR_BEAM_ENDPOINT_URL/health"  # Replace with actual URL after deployment
    response = requests.get(url)
    print("Health Check:", response.json())

if __name__ == "__main__":
    # Example usage
    # test_local_endpoint("path/to/your/image.jpg", "VNM")
    # health_check()
    print("Client script ready. Update the URL after deployment and test your endpoints!")
