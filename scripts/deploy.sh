#!/bin/bash

# GLM-4.5 Air Training Infrastructure Deployment Script
# Uses Azure Developer CLI (azd) for deployment

set -e

echo "=== GLM-4.5 Air Training Infrastructure Deployment ==="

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
azd env set AZURE_LOCATION "${AZURE_LOCATION:-East US}"
azd env set AZURE_ENV_NAME "${AZURE_ENV_NAME:-dev}"

# Deploy infrastructure
echo "Deploying Azure infrastructure for GLM-4.5 Air training..."
echo "This may take 15-20 minutes to complete..."

azd provision

# Get deployment outputs
echo "Retrieving deployment information..."
RESOURCE_GROUP=$(azd env get-values | grep AZURE_RESOURCE_GROUP_NAME | cut -d'=' -f2 | tr -d '"')
SUBSCRIPTION_ID=$(az account show --query id -o tsv)

# Display connection information
echo ""
echo "=== Deployment Completed Successfully ==="
echo ""
echo "Resource Group: $RESOURCE_GROUP"
echo "Subscription ID: $SUBSCRIPTION_ID"
echo ""

# Get VM information
echo "Compute instances:"
az vm list -g "$RESOURCE_GROUP" --query "[].{Name:name, Size:hardwareProfile.vmSize, State:powerState}" -o table

echo ""
echo "Private IP addresses:"
az vm list-ip-addresses -g "$RESOURCE_GROUP" --query "[].{Name:virtualMachine.name, PrivateIP:virtualMachine.network.privateIpAddresses[0]}" -o table

echo ""
echo "=== Next Steps ==="
echo "1. Wait 10-15 minutes for VM extensions to complete setup"
echo "2. Connect to the first VM as the master node:"
echo "   ssh $ADMIN_USERNAME@<FIRST_VM_PUBLIC_IP>"
echo "3. Run the LLaMA-Factory setup script:"
echo "   ./scripts/setup_llama_factory.sh"
echo "4. Start distributed training:"
echo "   ./scripts/start_training.sh"
echo ""
echo "Monitor training progress at: http://<FIRST_VM_PUBLIC_IP>:6006 (TensorBoard)"
echo ""
echo "To clean up resources when done:"
echo "azd down"