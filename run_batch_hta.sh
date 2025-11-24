#!/bin/bash
# Batch HTA Analysis Runner Script
# Automatically activate hta conda environment and run batch analysis

echo "Starting batch HTA analysis..."
echo "Activating conda environment: hta"

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hta

# Check if environment activation was successful
if [ $? -ne 0 ]; then
    echo "Error: Failed to activate conda environment 'hta'"
    echo "Please ensure conda is properly installed and hta environment exists"
    exit 1
fi

echo "Environment activated successfully"
echo "Python path: $(which python)"
echo ""

# Run batch analysis script
python batch_hta_analysis.py

# Save exit code
EXIT_CODE=$?

# Display completion message
if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "Batch analysis completed successfully!"
    echo "Results saved to: static/HTA/"
else
    echo ""
    echo "Batch analysis failed with exit code: $EXIT_CODE"
fi

# Return exit code
exit $EXIT_CODE
