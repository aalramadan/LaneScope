# The default image holds the analysis, the browser GUI, and the MCP server, and needs no GPU.
# --build-arg EXTRAS=gpu-cuda13, or gpu for a driver of CUDA 12, adds recording and timing.
FROM python:3.13-slim

ARG EXTRAS=mcp

# g++ compiles the recorder at the first recording, and its binutils demangle the kernel names.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

COPY . /opt/lanescope
RUN pip install --no-cache-dir "/opt/lanescope[${EXTRAS}]"

WORKDIR /work
EXPOSE 8765
ENTRYPOINT ["lanescope"]
CMD ["gui", "--demo", "--host", "0.0.0.0"]
