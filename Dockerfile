# ── Discord bridge (Node) ─────────────────────────────────────────────────────
# Only used by the optional "Discord Voice Channel" audio source (DISCORD.md).
# Built in its own stage so the final image just gets the node binary and the
# installed packages, not npm or any build tools.
# Same Debian as the final image: the native opus module is built per glibc version.
FROM node:26-trixie-slim AS discord-bridge
WORKDIR /bridge
COPY discord_bridge/package.json discord_bridge/package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund

FROM python:3.15-slim

# Install system dependencies + build tools (required for webrtcvad)
RUN apt-get update && apt-get install -y \
    portaudio19-dev \
    python3-pyaudio \
    ffmpeg \
    libsndfile1 \
    build-essential \
    python3-dev \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Remove build tools to slim down the image
RUN apt-get remove -y build-essential python3-dev && apt-get autoremove -y

# Copy application files (multiple sources -> destination must end with /)
# The app is split across several modules (see REFACTOR.md) and all of them
# are needed at startup — copy every top-level .py instead of listing them,
# so a newly added module (e.g. live_whisper.py) can't be forgotten here.
COPY *.py ./
COPY static/ ./static/

# Stop here when speech can't be told from noise: the app would start, and seem fine.
RUN python -c "import sys, vad; sys.exit(not vad.tells_speech_from_noise())"

# Discord bridge: Node runtime + the bridge script and its packages
COPY --from=discord-bridge /usr/local/bin/node /usr/local/bin/node
COPY --from=discord-bridge /bridge/node_modules ./discord_bridge/node_modules
COPY discord_bridge/*.js discord_bridge/package.json ./discord_bridge/

# Create required directories
RUN mkdir -p /voice_translator/vosk_models /voice_translator/argos_models /voice_translator/logs /voice_translator/fonts /app/settings

EXPOSE 7860

# First start: a default Vosk model (docker-entrypoint.sh); empty VOSK_DEFAULT_MODEL skips it.
ENV VOSK_DEFAULT_MODEL="vosk-model-small-en-us-0.15"
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

# Run the application with host/port arguments
CMD ["python", "voice_translator.py", "--host", "0.0.0.0", "--port", "7860"]