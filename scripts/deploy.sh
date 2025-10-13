#!/bin/bash

# GLM-4.5 Air Training Infrastructure Deployment Script
# Uses Azure Developer CLI (azd) for deployment to Azure ML workspace

set -e

echo "=== GLM-4.5 Air Training Infrastructure Deployment ==="
echo "Target: Azure Machine Learning Workspace"
echo ""

# Check prerequisites
echo "Checking prerequisites..."

# Check if azd is installed
if ! command -v azd &> /dev/null; then
    echo "Error: Azure Developer CLI (azd) is not installed."
    echo "Please install from: https://learn.microsoft.com/en-us/azure/developer/azure-developer-cli/install-azd"
    exit 1
fi

# Check if az cli is installed
if ! command -v az &> /dev/null; then
    echo "Error: Azure CLI is not installed."
    echo "Please install from: https://docs.microsoft.com/en-us/cli/azure/install-azure-cli"
    exit 1
fi

# Check Azure login
if ! az account show &> /dev/null; then
    echo "Please log in to Azure CLI first:"
    echo "az login"
    exit 1
fi

# Load environment variables
if [ -f ".env" ]; then
    echo "Loading environment variables from .env file..."
    export $(grep -v '^#' .env | xargs)
else
    echo "Warning: .env file not found. Using template values."
    if [ -f ".env.template" ]; then
        cp .env.template .env
        echo "Created .env file from template. Please edit it with your values."
        exit 1
    fi
fi

# Validate SSH key
if [ -z "$SSH_PUBLIC_KEY_PATH" ]; then
    SSH_PUBLIC_KEY_PATH="$HOME/.ssh/id_rsa.pub"
fi

if [ ! -f "$SSH_PUBLIC_KEY_PATH" ]; then
    echo "Error: SSH public key not found at $SSH_PUBLIC_KEY_PATH"
    echo "Please generate an SSH key pair:"
    echo "ssh-keygen -t rsa -b 4096 -C 'your-email@example.com'"
    exit 1
fi

# Read SSH public key
SSH_PUBLIC_KEY=$(cat "$SSH_PUBLIC_KEY_PATH")
export SSH_PUBLIC_KEY

echo "SSH public key loaded successfully"

# Initialize azd if not already done
if [ ! -f ".azure/config.json" ]; then
    echo "Initializing Azure Developer CLI project..."
    azd init --template .
fi

# Set environment variables for azd
azd env set SSH_PUBLIC_KEY "$SSH_PUBLIC_KEY"
azd env set AZURE_SUBSCRIPTION_ID "${AZURE_SUBSCRIPTION_ID}"
azd env set AZURE_RESOURCE_GROUP "${AZURE_RESOURCE_GROUP}"
azd env set AZURE_LOCATION "${AZURE_LOCATION:-East US 2}"
azd env set AZURE_ENV_NAME "${AZURE_ENV_NAME:-dev}"
azd env set AML_WORKSPACE_NAME "${AML_WORKSPACE_NAME}"
azd env set VM_SIZE "${VM_SIZE:-Standard_NC80adis_H100_v5}"
azd env set VNET_NAME "${VNET_NAME}"
azd env set SUBNET_NAME "${SUBNET_NAME}"
azd env set VNET_RESOURCE_GROUP "${VNET_RESOURCE_GROUP}"

# Deploy infrastructure
echo "Deploying Azure ML compute instances for GLM-4.5 Air training..."
echo "Resource Group: ${AZURE_RESOURCE_GROUP}"
echo "AML Workspace: ${AML_WORKSPACE_NAME}"
echo "This will create 5 H100 compute instances in the AML workspace..."
echo "This may take 10-15 minutes to complete..."

azd provision

# Get deployment outputs
echo "Retrieving deployment information..."
RESOURCE_GROUP="${AZURE_RESOURCE_GROUP}"
SUBSCRIPTION_ID="${AZURE_SUBSCRIPTION_ID}"
AML_WORKSPACE="${AML_WORKSPACE_NAME}"

# Display connection information
echo ""
echo "=== Deployment Completed Successfully ==="
echo ""
echo "Resource Group: $RESOURCE_GROUP"
echo "Subscription ID: $SUBSCRIPTION_ID"
echo "AML Workspace: $AML_WORKSPACE"
echo ""

# Get compute instance information
echo "Azure ML Compute Instances:"
az ml compute list -g "$RESOURCE_GROUP" -w "$AML_WORKSPACE" --query "[?contains(name, 'glm45')].{Name:name, VMSize:properties.vmSize, State:properties.state}" -o table

echo ""
echo "=== Next Steps ==="
echo "1. Wait 5-10 minutes for compute instances to be fully provisioned"
echo "2. Access compute instances through Azure ML Studio:"
echo "   https://ml.azure.com"
echo "3. Connect via SSH or Jupyter/VSCode from Azure ML Studio"
echo "4. Clone this repository on the compute instances"
echo "5. Run the training setup script:"
echo "   ./scripts/setup_llama_factory.sh"
echo "6. Start distributed training:"
echo "   ./scripts/start_training.sh"
echo ""
echo "To manage compute instances:"
echo "az ml compute list -g $RESOURCE_GROUP -w $AML_WORKSPACE"
echo "az ml compute stop --name <instance-name> -g $RESOURCE_GROUP -w $AML_WORKSPACE"
echo ""
echo "To clean up resources when done:"
echo "az ml compute delete --name <instance-name> -g $RESOURCE_GROUP -w $AML_WORKSPACE"