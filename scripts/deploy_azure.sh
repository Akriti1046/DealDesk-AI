#!/usr/bin/env bash
# Azure deployment script for DealDesk AI
# Usage: ./scripts/deploy_azure.sh

set -e

RESOURCE_GROUP="dealdesk-rg"
LOCATION="eastus"
ACR_NAME="dealdeskregistry"
API_IMAGE="dealdesk-api:latest"
UI_IMAGE="dealdesk-ui:latest"

echo "🚀 Deploying DealDesk AI to Azure..."

# 1. Create resource group
echo "Creating resource group..."
az group create --name $RESOURCE_GROUP --location $LOCATION

# 2. Create Azure Container Registry
echo "Creating Azure Container Registry..."
az acr create --resource-group $RESOURCE_GROUP --name $ACR_NAME --sku Basic

# 3. Login to ACR
echo "Logging in to ACR..."
az acr login --name $ACR_NAME

# 4. Build and push images
echo "Building API image..."
docker build -t $ACR_NAME.azurecr.io/$API_IMAGE -f Dockerfile .
docker push $ACR_NAME.azurecr.io/$API_IMAGE

echo "Building UI image..."
docker build -t $ACR_NAME.azurecr.io/$UI_IMAGE -f Dockerfile.ui .
docker push $ACR_NAME.azurecr.io/$UI_IMAGE

# 5. Deploy using Bicep
echo "Deploying infrastructure..."
az deployment group create \
  --resource-group $RESOURCE_GROUP \
  --template-file azure/infra.bicep \
  --parameters location=$LOCATION registryName=$ACR_NAME

echo "✅ Deployment complete!"
echo "API URL: https://dealdesk-api.azurecontainerapps.io"
echo "UI URL: https://dealdesk-ui.azurecontainerapps.io"