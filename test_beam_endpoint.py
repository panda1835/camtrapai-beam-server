#!/usr/bin/env python3
"""
Test script for Beam SpeciesNet inference endpoint
"""
import requests
import base64
import json
import time
from PIL import Image
from io import BytesIO
import os

BEAM_ENDPOINT_URL = "YOUR_BEAM_ENDPOINT_URL"  # Replace with your actual Beam endpoint URL
BEAM_API_KEY = "YOUR_BEAM_API_KEY"  # Replace with your actual Beam API key
TEST_IMAGE = "test.jpg" # Keep or replace with your test image path

def encode_image_to_base64(image_path):
    """Convert image file to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def create_test_image():
    """Create a simple test image if no image is available"""
    # Create a simple colored rectangle as test image
    img = Image.new('RGB', (400, 300), color='green')
    test_path = "test_image.jpg"
    img.save(test_path)
    print(f"✅ Created test image: {test_path}")
    return test_path

def test_beam_endpoint(image_path=None, country="VNM"):
    """Test the Beam inference endpoint"""
    
    if BEAM_ENDPOINT_URL == "YOUR_BEAM_ENDPOINT_URL":
        print("❌ Please update BEAM_ENDPOINT_URL with your actual Beam deployment URL!")
        return None

    if BEAM_API_KEY == "YOUR_BEAM_API_KEY":
        print("❌ Please update BEAM_API_KEY with your actual Beam API key!")
        return None

    # Handle image input
    if image_path is None or not os.path.exists(image_path):
        print("🖼️  No image provided or image not found. Creating test image...")
        image_path = create_test_image()
    
    print(f"🧪 Testing Beam endpoint with image: {image_path}")
    print(f"🌍 Country: {country}")
    print(f"🔗 Endpoint: {BEAM_ENDPOINT_URL}")
    
    try:
        # Encode image to base64
        print("📤 Encoding image to base64...")
        image_b64 = encode_image_to_base64(image_path)
        print(f"✅ Image encoded successfully (size: {len(image_b64)} chars)")
        
        # Prepare the payload
        payload = {
            "image": image_b64,
            "country": country
        }
        
        print("🚀 Sending request to Beam endpoint...")
        start_time = time.time()
        
        # Make the request
        response = requests.post(
            BEAM_ENDPOINT_URL,
            json=payload,
            headers = {
                "Authorization": f"Bearer {BEAM_API_KEY}",
                "Content-Type": "application/json"
            },
            timeout=120  # 2 minute timeout for ML inference
        )
        
        end_time = time.time()
        request_time = end_time - start_time
        
        print(f"📊 Request completed in {request_time:.2f} seconds")
        print(f"📈 Status code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Inference successful!")
            print("=" * 50)
            
            # Display results
            if "execution_time" in result:
                print(f"⏱️  Server execution time: {result['execution_time']:.2f} seconds")
            
            if "predictions" in result:
                print("🔍 Predictions:")
                for i, prediction in enumerate(result["predictions"], 1):
                    print(f"   {i}. File: {prediction.get('filepath', 'N/A')}")
                    print(f"      Prediction: {prediction.get('prediction', 'N/A')}")
            
            print("=" * 50)
            print("📋 Full Response:")
            print(json.dumps(result, indent=2))
            
            return result
            
        else:
            print(f"❌ Request failed with status {response.status_code}")
            print(f"📄 Response: {response.text}")
            return None
            
    except requests.exceptions.Timeout:
        print("❌ Request timed out. The model might be cold-starting (first request can take longer).")
        return None
    except requests.exceptions.ConnectionError:
        print("❌ Connection error. Check if the endpoint URL is correct and accessible.")
        return None
    except Exception as e:
        print(f"❌ Exception occurred: {str(e)}")
        return None

def test_with_multiple_images(image_paths, country="VNM"):
    """Test with multiple images"""
    print(f"🔄 Testing with {len(image_paths)} images...")
    
    results = []
    for i, image_path in enumerate(image_paths, 1):
        print(f"\n--- Test {i}/{len(image_paths)} ---")
        result = test_beam_endpoint(image_path, country)
        results.append(result)
        
        # Small delay between requests
        if i < len(image_paths):
            time.sleep(2)
    
    return results

def main():
    """Main test function"""
    print("🚀 Beam SpeciesNet Endpoint Tester")
    print("=" * 50)
    
    # Test with single image
    # Option 1: Use your own image
    test_beam_endpoint(TEST_IMAGE, "VNM")

    # Option 2: Test with multiple images (uncomment to use)
    # image_list = ["test2.jpg", "test2.jpg", "test2.jpg"]
    # test_with_multiple_images(image_list, "VNM")

if __name__ == "__main__":
    main()
