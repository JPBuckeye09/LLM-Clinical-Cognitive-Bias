#SBATCH --job-name=function_fixedness_thinking
#SBATCH --account=YOUR_ACCOUNT_ID 
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48GB
#SBATCH --partition=nextgen
#SBATCH --output=output/function_output_%j.out
#SBATCH --error=output/function_output_%j.err


# Load CUDA environment
module load cuda/11.8.0

# Activate virtual environment by navigating to venv location, if using a venv
# source .../.venv/bin/activate

# cd to folder containing python script and this slurm script

# Hugging face authentication
export HUGGINGFACE_HUB_TOKEN=$HF_TOKEN

# Run the script
python function_fixedness_thinking.py