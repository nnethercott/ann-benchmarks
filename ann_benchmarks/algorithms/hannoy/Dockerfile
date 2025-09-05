FROM ann-benchmarks

# Install dependencies for Rust, Python build tools, and curl
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        git \
        build-essential \
        libssl-dev \
        pkg-config \
        python3-venv \
        python3-dev && \
    rm -rf /var/lib/apt/lists/*

# Install Rust
RUN curl https://sh.rustup.rs -sSf | sh -s -- -y
ENV PATH="/root/.cargo/bin:$PATH"

# Install uv (Universal Virtualenv manager)
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

# Set up Python virtual environment using uv
RUN uv tool install maturin

# Clone Hannoy repository and checkout python branch
RUN git clone https://github.com/nnethercott/hannoy && \
  cd hannoy && git checkout python && \
  maturin build

# Install the wheel
RUN pip3 install hannoy/target/wheels/*.whl

# Test import
RUN python3 -c 'import hannoy'
