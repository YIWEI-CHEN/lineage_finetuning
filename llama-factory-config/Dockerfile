# Docker Environment for GLM-4.5 Air Training with LLaMA-Factory

FROM nvidia/cuda:12.2-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    cmake \
    ninja-build \
    libopenmpi-dev \
    openssh-server \
    sudo \
    vim \
    htop \
    screen \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Create training user
RUN useradd -m -s /bin/bash trainer && \
    echo "trainer:trainer" | chpasswd && \
    usermod -aG sudo trainer && \
    echo "trainer ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

# Switch to training user
USER trainer
WORKDIR /home/trainer

# Install Python packages
RUN python3.10 -m pip install --upgrade pip setuptools wheel

# Clone and install LLaMA-Factory
RUN git clone https://github.com/hiyouga/LLaMA-Factory.git && \
    cd LLaMA-Factory && \
    pip install -e .

# Install additional dependencies for GLM-4.5 and GRPO
RUN pip install \
    torch \
    transformers[torch] \
    datasets \
    accelerate \
    deepspeed \
    peft \
    bitsandbytes \
    tensorboard \
    wandb \
    sentencepiece \
    zhipuai \
    mpi4py

# Create working directories
RUN mkdir -p /home/trainer/data/{datasets,checkpoints,logs,models}

# Copy configuration files
COPY llama-factory-config/ /home/trainer/LLaMA-Factory/
COPY scripts/setup_distributed.sh /home/trainer/

# Set up SSH for distributed training
USER root
RUN mkdir /var/run/sshd && \
    sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config && \
    sed 's@session\s*required\s*pam_loginuid.so@session optional pam_loginuid.so@g' -i /etc/pam.d/sshd

USER trainer

# Generate SSH keys for passwordless communication
RUN ssh-keygen -t rsa -f ~/.ssh/id_rsa -N "" && \
    cat ~/.ssh/id_rsa.pub >> ~/.ssh/authorized_keys && \
    chmod 600 ~/.ssh/authorized_keys

# Expose ports for distributed training and monitoring
EXPOSE 22 29500 6006 8080

# Set entrypoint
COPY scripts/docker_entrypoint.sh /home/trainer/
USER root
RUN chmod +x /home/trainer/docker_entrypoint.sh
USER trainer

ENTRYPOINT ["/home/trainer/docker_entrypoint.sh"]
CMD ["bash"]