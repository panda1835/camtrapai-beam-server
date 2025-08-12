# SpeciesNet Beam Inference Server

This repository deploys SpeciesNet model into a serverless Beam inference API.

## Files

- `app.py` - Main Beam application with inference endpoint
- `test_endpoint.py` - Simple test script for the deployed endpoint  
- `requirements.txt` - Python dependencies
- `deploy.sh` - Deployment script

## Setup & Deployment
This guide assumes you're using a Mac or Linux-based machine. For Windows users, please adjust the commands accordingly.

### 1. Create a Beam account
Create an account on [Beam](https://platform.beam.cloud/). You’ll get $30 of free credit when you signup!


### 2. Create and Activate a Python Virtual Environment
Activate a Python virtualenv, which is where you’ll install the Beam SDK.
```bash
# For Mac/Linux
python3 -m venv .venv && source .venv/bin/activate

# For Windows
python -m venv .venv && .venv\Scripts\activate
```

### 3. Register API Token and Install SDK
Retrieve your API token from the dashboard, on the [API Keys](https://platform.beam.cloud/settings/api-keys) page.

Paste the token in the command below to install the Beam SDK. Make sure to replace `[TOKEN]` with your actual token.

```bash
pip install beam-client && beam configure default --token [TOKEN]
```

### 4. Deploy the Application
**Note:** When you deploy again in the future, remember to activate the virtual environment from Step 2.

```bash
beam deploy app.py:predict
```

### 5. Test Your Deployment

1. Copy the endpoint URL from the deployment output
2. Update `BEAM_ENDPOINT_URL` and `BEAM_API_KEY` in `test_beam_endpoint.py`
3. Run the test:
```bash
python test_beam_endpoint.py
```

## API Endpoints

### POST /predict
Inference endpoint that accepts:
```json
{
    "image": "base64_encoded_image_string",
    "country": "VNM"  // optional, defaults to "VNM"
}
```

Returns:
```json
{
    "predictions": [...],
    "execution_time": 1.23
}
```

## Usage Example

```python
import requests
import base64

# Encode your image
with open("wildlife_image.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

# Make prediction
response = requests.post(
    "https://your-app.beam.cloud/predict",
    json={"image": image_b64, "country": "VNM"}
)

result = response.json()
print(f"Predictions: {result['predictions']}")
```

## Configuration

You can modify the Beam app configuration in `app.py`:

- `cpu`: Number of CPU cores (1, 2, 4, 8)
- `memory`: RAM allocation ("1Gi", "2Gi", "4Gi", "8Gi", "16Gi")  
- `gpu`: GPU type ("T4", "A10G", "A100-40GB", "A100-80GB")
- `python_packages`: Additional Python packages to install

## Notes

- Temporary files are automatically cleaned up after inference. No file is stored.
- The model is loaded once when the container starts for efficiency
