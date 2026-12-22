# ⚠️ **AI ALERT**

As a software developer with limited Python expertise, I directed the development of srt-translator by iteratively prompting AI language models (Claude and DeepSeek) to generate the majority of the code. Through systematic debugging, precise requirements, and continuous validation of the AI's output, I guided the project from concept to a fully functional application. This process demonstrates my ability to leverage AI tools effectively while retaining full ownership of problem‑solving and architectural decisions.

# Voice Translator

Speak, and read it live in another language. Captions for calls and streams, on one page.

![The page while somebody talks](./images/live.png)

## What it does

- **Listens** to your microphone, a shared tab or screen, a Discord call, or a sound card in the server
- **Writes it down** with Vosk or Moonshine (run here) or any Whisper server
- **Translates** with Argos (runs here), an AI model, LibreTranslate or Whisper
- **Shows it in OBS** as a browser source, with your own font, colours and place
- **Keeps** what was said on the page, to copy or save
- **Can stay open to everyone**: each visitor gets a private session, within limits

## 📋 Requirements

### System Requirements

- **Python 3.11 or 3.12** (recommended – Python 3.14 may have package compatibility issues)
- PortAudio (for audio input)
- Vosk models (download separately)
- (Optional) Argos Translate models for offline translation
- (Optional) Whisper server for online transcription/translation

### Python Dependencies

See `requirements.txt` for the full, current list (fastapi, uvicorn, vosk, sounddevice, moonshine-voice, webrtcvad, numpy, requests, translators, argostranslate, and a few supporting packages). For running the test suite, see `requirements-dev.txt`.

## 🚀 Installation

### Method 1: Local Installation

1. **Clone or download this repository**

2. **Install system dependencies** (if needed)

   **Ubuntu/Debian:**

   ```bash
   sudo apt-get update
   sudo apt-get install portaudio19-dev python3-pyaudio
   ```

   **macOS:**

   ```bash
   brew install portaudio
   ```

3. **Create and activate a virtual environment**

   ```bash
   python3 -m venv venv
   source venv/bin/activate # On Windows: venv\Scripts\activate
   ```

4. **Install Python dependencies**

   ```bash
   pip install -r requirements.txt
   ```

5. **Download Vosk models**

   Use the included `download_vosk_models.py` script:

   ```bash
   python download_vosk_models.py --list --lang en-us        # see what's available
   python download_vosk_models.py --lang en-us --small       # current small English model
   python download_vosk_models.py vosk-model-small-es-0.42   # an exact model by name
   ```

   Models are placed in the `vosk_models/` directory.

6. **(Optional) Download Argos Translate models for offline translation**

   ```bash
   python download_argos_model.py en es # install English→Spanish
   python download_argos_model.py --common # install a set of common pairs
   ```

   Models are stored in `argos_models/`.

7. **Run the application**

   ```bash
   python voice_translator.py --home
   ```

   Open your browser at <http://localhost:7860>.

### Method 2: Docker Deployment

You need Docker with Compose. Nothing else.

```bash
git clone https://git.kreative-kompas.com/khyretos/voice-translator.git
cd voice-translator
docker compose up -d --build
```

Open `http://<this computer>:7860`. For yourself or your home, first put `VT_HOME=true` in `.env`
(see [Who can use it](#-who-can-use-it)). That is the whole install: the first start downloads a small
English Vosk model into `./vosk_models/` (pick another with `VOSK_DEFAULT_MODEL` in `.env`, or add
more with `docker compose run --rm voice-translator python download_vosk_models.py --list`);
Moonshine and Whisper fetch their own models.

Optional, in files next to `docker-compose.yml`:

- `.env` (see `.env.example`): port, default Vosk model, Discord bot token, and the rules for an
  [open site](#-who-can-use-it).
- `docker-compose.override.yml` (see `docker-compose.override.example.yml`): a sound card
  (`/dev/snd`, Linux hosts) for the "Server sound card" source, a reverse proxy's network, a fixed
  container name. Without a sound card, use your own microphone or a shared tab.

Behind a reverse proxy: forward your domain to port 7860 (websockets on) and set
`VT_PORT=127.0.0.1:7860`.

Update: `git pull && docker compose up -d --build` (the files are baked into the image,
so a restart alone doesn't pick them up).

### Docker – Additional Notes

- **Building the image** requires internet access to download `gcc` and Python headers inside the container; these build tools are removed again afterward to keep the image slim.
- **Audio access** on Linux: add `/dev/snd` in `docker-compose.override.yml` (see the example). On macOS/Windows, Docker Desktop has no `/dev/snd`; use your own microphone or a shared tab instead.
- **Moonshine (local ONNX model)** is included in `requirements.txt` by default now.
- **Folders** – `./vosk_models`, `./argos_models`, `./moonshine_models`, `./fonts`, `./logs` and **`./settings`** (where every named session's settings live) are created next to `docker-compose.yml` on the first start and kept across rebuilds.
- **Sessions are permanent by default** — silence never stops a session, however long it lasts. Recognition only stops by itself when the audio source is actually gone (**Settings → Sound → Stop when the sound is gone**). `IDLE_SESSION_TIMEOUT_SECONDS` in `.env` is opt-in (off by default, `0`) and even when set only ever considers *stopped* sessions left idle, never a running one. See [SESSIONS.md](./SESSIONS.md).
- **Discord support** — the image also contains Node.js and the Discord bridge's packages (a separate build stage). A bot token can go in `DISCORD_BOT_TOKEN` in `.env`, or per session in the settings. See [DISCORD.md](./DISCORD.md).

## How to use it

1. Pick **Listen to**, **Speech engine**, **Spoken language** and **Translate to**.
2. Press **Start** and talk.
3. For a stream: copy the address under **Put it on your stream** into a **Browser** source in OBS.

The bars next to the button show how loud it really is. The coloured ones count as speech.

Everything else is under **Settings**:

| Tab | What is there |
| --- | --- |
| Speech | Vosk, Whisper or Moonshine, and their servers and models |
| Sound | Where the sound comes from, a sound test, when something counts as speech |
| Translation | Argos, AI model, LibreTranslate or Whisper, and their servers |
| Captions | Four quick looks, font, colours, place, outline, reading speed |
| Session | Open, make or close sessions, the log, reset |

![The settings, next to the captions](./images/settings.png)

More about each part:

- [AUDIO_SOURCES.md](./AUDIO_SOURCES.md): microphone, tab, screen, virtual devices
- [DISCORD.md](./DISCORD.md): captions for everyone in a voice channel
- [AI_TRANSLATION.md](./AI_TRANSLATION.md): your own prompt, address and request
- [RECOGNITION_QUALITY.md](./RECOGNITION_QUALITY.md): fewer mistakes, less delay
- [SESSIONS.md](./SESSIONS.md): how sessions work
- [CONFIG_EXAMPLES.txt](./CONFIG_EXAMPLES.txt): ready-to-use setups
- [TROUBLESHOOTING.md](./TROUBLESHOOTING.md): when something doesn't work

### OBS

- 1920×200 makes a caption bar. For subtitles over the whole stream use 1920×1080 and **Captions → Place → Bottom**.
- **Background covers → Only behind text** leaves the rest see-through. No custom CSS needed.
- Changes to the look show up in OBS by themselves.
- **Pick your own address** gives a readable one, like `/popout/my_stream`. It stays the same after a restart.

### Your own fonts

Put `.ttf`, `.otf`, `.woff` or `.woff2` files in `fonts/`. They appear in the font list.

## 🔓 Who can use it

**Only you or your home:** set `VT_HOME=true` in `.env`, or start with `--home`. Whoever can open the
page can then use and change everything. Never do this on the internet.

**Open to everyone:** set these two in `.env`.

```bash
VT_OWNER_KEY=<a long random password>
VT_OWN_HOSTS=<the name of your site, like voice.example.com>
```

With nothing set, everybody is a visitor and nobody is the owner. An owner key always wins from
`VT_HOME`. On an open site:

- **Visitors** need no login. Each gets a private session that only opens in their own browser.
- **You** open `/?session=main`, type the owner key once, and that browser is the owner's from then on.
  Sessions that existed before are yours too.
- **"This site's" servers**: the Whisper, AI and LibreTranslate servers set up in `main` can be used by
  visitors. They never see the address or the key.
- **A visitor's own server** has to be on the public internet. Addresses in your home network, and
  your site's own address, are refused.
- **What visitors say isn't saved.** Their settings are, for 30 days.
- The addresses for OBS keep working for whoever has them.

Limits for visitors. You have none.

| Variable | Default | What it limits |
| --- | --- | --- |
| `VT_MAX_LISTENERS` | 4 | Visitors listening at the same time |
| `VT_MAX_LISTENERS_PER_IP` | 2 | The same, from one address |
| `VT_MAX_MINUTES` | 60 | How long one turn lasts |
| `VT_SERVER_SLOTS` | 2 | Requests to each of your servers at the same time |
| `VT_MAX_MODEL_MB` | 500 | Largest Vosk model a visitor may load |
| `VT_MAX_SESSIONS` | 200 | Visitor sessions in memory |
| `VT_VISITOR_IDLE_MINUTES` | 30 | When a stopped one leaves memory |
| `VT_VISITOR_KEEP_DAYS` | 30 | When its saved settings are deleted |

`0` means no limit for the first three, `VT_MAX_MODEL_MB` and `VT_MAX_SESSIONS`. The reverse proxy has
to pass `X-Forwarded-For`, or all visitors count as one address.

## 🔧 Configuration

| Argument | Variable | Default |
| --- | --- | --- |
| `--host` | `VT_HOST` | `0.0.0.0` |
| `--port` | `VT_LISTEN_PORT` | `7860` |
| `--home` | `VT_HOME` | off: see [Who can use it](#-who-can-use-it) |

- `VOSK_DEFAULT_MODEL`: Vosk model the first start downloads when `vosk_models/` is empty (default `vosk-model-small-en-us-0.15`; empty: none)
- `IDLE_SESSION_TIMEOUT_SECONDS`: free the memory of **stopped** sessions after this many idle seconds (default `0`: never)
- `DISCORD_BOT_TOKEN`: bot for your own sessions that leave the token empty. Never used for visitors.
- The `VT_…` limits: see [Who can use it](#-who-can-use-it)

### Servers in .env

The Whisper, AI and LibreTranslate servers can be set in `.env`, so a key is never typed into the page:

| Server | Address | Key | Model |
| --- | --- | --- | --- |
| Whisper | `VT_WHISPER_HOST` | `VT_WHISPER_KEY` | `VT_WHISPER_MODEL` |
| AI model | `VT_AI_HOST` | `VT_AI_KEY` | `VT_AI_MODEL` |
| LibreTranslate | `VT_LIBRETRANSLATE_HOST` | `VT_LIBRETRANSLATE_KEY` | |

- Use the address as the container sees it, so a server that only answers at home works too.
- They are then **This site's** servers, chosen by default in your own sessions.
- They come before what is typed in `main`. An empty key means the server needs none.

When a server fails, the page says so and why. The captions go on without the translation, and nothing
about it shows on your stream.

Your own sessions are logged on the page (**Session → Log**) and in `logs/`.

## 📁 Project structure

```text
voice_translator.py     Starts the web server
web.py                  The page, its JSON API, the audio WebSocket, the OBS popout
static/                 The page itself: HTML, CSS and JavaScript, no build step
app_core.py             VoiceTranslatorApp (one per session) and the list of sessions
settings_schema.py      Every setting: its default, its limits, and how the page shows it
access.py               Owner and visitors, limits, and which addresses may be called
session.py              Session names
settings_store.py       Saves each session's settings in settings/<name>.json
vad.py                  Tells speech from silence and noise
subtitles.py            What is on screen, and for how long
recognizers.py          Argos, Whisper, Moonshine, and the filter for made-up sentences
live_whisper.py         Whisper requests in order, without a queue building up
translators.py          AI, LibreTranslate and Argos
audio_input.py          Server sound cards at any sample rate
discord_source.py       Starts the Discord bridge
discord_pipeline.py     Speech recognition for each person in the call
discord_bridge/         The Discord bot (Node.js)
logger.py               The log
tests/                  pytest
```

Colours and the four themes come from `static/kk-theme.css`. `static/app.css` only uses its variables.
To add a setting, add one line to `settings_schema.py`: the page draws it.

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest
```

It takes a few seconds and needs no models, sound card or servers. The Discord test runs the real
bridge with made-up speakers, and is skipped without Node.

## 📝 License

This project uses, among others:

- Vosk: Apache 2.0
- FastAPI: MIT, Uvicorn: BSD
- Argos Translate: MIT
- Inter and JetBrains Mono: SIL Open Font License
