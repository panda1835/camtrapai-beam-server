#!/bin/bash

# Beam deployment script for SpeciesNet inference server
# For MacOS/Linux

echo "🚀 Deploying SpeciesNet to Beam..."

# Check if beam CLI is installed
if ! command -v beam &> /dev/null; then
    # echo "❌ Beam CLI not found. Installing..."
    # pip install beam-client
    source .venv/bin/activate
fi

# Login to Beam (you'll need to do this once)
echo "📝 Please make sure you're logged in to Beam:"
echo "   Run: beam configure"
echo "   Then provide your Beam API key"
echo ""

# Deploy the app
echo "🔧 Deploying the application..."
beam deploy app.py:predict

echo "✅ Deployment complete!"
echo ""
echo "📋 Next steps:"
echo "1. Copy the endpoint URL from the deployment output"
echo "2. Update the URL in test_endpoint.py"
echo "3. Test your API using python test_endpoint.py"
