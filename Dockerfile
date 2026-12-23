# The default image holds the analysis, the browser GUI, and the MCP server, and needs no GPU.
# --build-arg EXTRAS=gpu-cuda13, or gpu for a driver of CUDA 12, adds recording and timing.
FROM python:3.14-slim

# g++ compiles the recorder at the first recording, and its binutils demangle the kernel names.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

ARG EXTRAS=mcp
COPY . /opt/lanescope
RUN pip install --no-cache-dir "/opt/lanescope[${EXTRAS}]"

# The user of the image owns what it writes to /work. Give it the IDs of the host user with
# --build-arg USER_ID="$(id -u)" --build-arg GROUP_ID="$(id -g)" when these are not 1000.
ARG USER_ID=1000
ARG GROUP_ID=1000
RUN (getent group "${GROUP_ID}" || groupadd --gid "${GROUP_ID}" lanescope) \
    && useradd --non-unique --uid "${USER_ID}" --gid "${GROUP_ID}" --create-home lanescope \
    && mkdir /work /cache \
    && chown "${USER_ID}:${GROUP_ID}" /work /cache

# The recorder builds and the Nsight Compute of get-ncu, kept across runs in a named volume.
ENV LANESCOPE_CACHE=/cache
VOLUME /cache

USER lanescope
WORKDIR /work
EXPOSE 8765
ENTRYPOINT ["lanescope"]
CMD ["gui", "--demo", "--host", "0.0.0.0"]
