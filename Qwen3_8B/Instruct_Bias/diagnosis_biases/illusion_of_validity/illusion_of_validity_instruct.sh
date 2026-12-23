#SBATCH --job-name=illusion_of_validity_instruct
#SBATCH --account=YOUR_ACCOUNT_ID 
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48GB
#SBATCH --partition=nextgen
#SBATCH --output=output/illusion_output_%j.out
#SBATCH --error=output/illusion_output_%j.err


# Load CUDA environment
module load cuda/11.8.0

# Activate virtual environment by navigating to venv location, if using a venv
# source .../.venv/bin/activate

# cd to folder containing python script and this slurm script

# Hugging face authentication
export HUGGINGFACE_HUB_TOKEN=$HF_TOKEN

# Run the script
python illusion_of_validity_instruct.py