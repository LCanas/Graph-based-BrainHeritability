# Base it on the official cluster PyTorch image provided by KCL BMEIS
FROM nvcr.io/nvidia/pytorch:22.11-py3

ARG USER_ID
ARG GROUP_ID
ARG USER

# Setup the user permissions exactly as KCL requires to avoid file ownership issues
RUN addgroup --gid $GROUP_ID $USER && \
    adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID $USER

WORKDIR /nfs/home/$USER

# Set up environment variables from your original setup
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/nfs/home/$USER/NeuroSpectral-GNN

# Copy requirements list first to utilize Docker build caching
COPY requirements.txt .

# Upgrade pip and install all project dependencies (including PyG, Nilearn, Scikit-Learn)
# NOTE: We use `--no-cache-dir` to keep the image slim, and don't re-install heavy torch packages 
# since they are already pre-optimized inside the NVIDIA base image.
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir -r requirements.txt

# Maintain user ownership of the home workspace directory
USER $USER