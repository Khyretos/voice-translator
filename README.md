<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/branding/banner-dark.png">
    <img src="docs/branding/banner-light.png" alt="Voice Translator: Speak. Read it live." width="100%">
  </picture>
</p>

Voice Translator gives live captions and translation for calls and streams, on your own computer or server.

# Voice Translator

Speak, and read it live in another language. Voice Translator listens to your microphone, a tab, a
Discord call or a sound card, writes down what is said, translates it, and puts the captions on your
screen and your stream. It runs on your own computer or server, and works in any browser.

![The page while somebody talks](./images/live.png)

## What it does

**Listens**

- Your microphone, a shared tab or screen, or a sound card in the server
- A Discord call, with separate captions, name and picture for each person
- Reconnects by itself, and tells you when the sound is really gone

**Understands**

- Three speech engines: Vosk and Moonshine run here, Whisper is the most accurate
- 99 languages with Whisper, 20 or more with Vosk, 8 with Moonshine
- Words appear while you are still talking
- Filters out knocks, background noise, and the sentences Whisper makes up in silence

**Translates**

- Argos works without internet. An AI model gives the best sentences. LibreTranslate and Whisper work too
- Your own prompt, address and request for servers that work differently

**Shows**

- On the page, and in OBS as a browser source that keeps its address after a restart
- Your font, colours, size, place, outline and background, or one of four ready looks
- Everything that was said, to copy or save as text

**Stays private**

- Runs on your own machine. With Vosk or Moonshine and Argos, no sound or text leaves it
- Can be open to everyone without a login: each visitor gets a private session, within limits
- Saved keys never go back to a browser, and only to the server they were saved for

## Start

You need Docker with Compose.

```bash
git clone https://git.kreative-kompas.com/khyretos/voice-translator.git
cd voice-translator
echo "VT_HOME=true" > .env   # only you or your home; for a public site see "Who can use it"
docker compose up -d --build
```

Open `http://localhost:7860`. The first start downloads a small English model for Vosk.

Then:

1. Pick **Listen to**, **Speech engine**, **Spoken language** and **Translate to**.
2. Press **Start** and talk.
3. For a stream: copy the address under **Put it on your stream** into a **Browser** source in OBS.

A browser only gives a microphone to `https://` pages and to `localhost`.

Without Docker: see [QUICKSTART.md](./QUICKSTART.md).

## Documentation

| Guide | What is in it |
| --- | --- |
| [Quick start](./QUICKSTART.md) | With and without Docker, first use, OBS |
| [Sound sources](./AUDIO_SOURCES.md) | Microphone, tab, screen, virtual devices, sound card |
| [Discord](./DISCORD.md) | Make the bot and caption everyone in a call |
| [Better recognition](./RECOGNITION_QUALITY.md) | Fewer mistakes, less delay |
| [Servers and prompts](./AI_TRANSLATION.md) | AI and Whisper servers, your own prompt and request |
| [Sessions](./SESSIONS.md) | Names, what stops one, what is saved, reverse proxy |
| [Example setups](./CONFIG_EXAMPLES.txt) | Ready to use |
| [Troubleshooting](./TROUBLESHOOTING.md) | When something doesn't work |
| [How it is built](./REFACTOR.md) | For developers |

## Settings

| Tab | What is there |
| --- | --- |
| Speech | The speech engine, its server and model |
| Sound | Where the sound comes from, a sound test, when something counts as speech |
| Translation | The translator, its server and prompt |
| Captions | Four ready looks, font, colours, place, outline, reading speed |
| Session | Open, make or close sessions, the log, reset |

![The settings, next to the captions](./images/settings.png)

**OBS**

- 1920×200 makes a caption bar. For subtitles over the whole stream use 1920×1080 and **Captions → Place → Bottom**.
- **Background covers → Only behind text** leaves the rest see-through. No custom CSS needed.
- Changes to the look show up in OBS by themselves.
- **Pick your own address** gives a readable one, like `/popout/my_stream`.

**Your own fonts:** put `.ttf`, `.otf`, `.woff` or `.woff2` files in `fonts/`.

## Who can use it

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

Limits for visitors. The owner has none.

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

## More about Docker

- **Another model:** `docker compose run --rm voice-translator python download_vosk_models.py --list`,
  or `VOSK_DEFAULT_MODEL` in `.env` for the first start. Moonshine and Whisper get their own.
- **A sound card** (Linux): add `/dev/snd` in `docker-compose.override.yml`, see
  `docker-compose.override.example.yml`. That file is also the place for a proxy's network or a fixed name.
- **Behind a reverse proxy:** send the domain to port 7860 with WebSockets on, and set `VT_PORT=127.0.0.1:7860`.
- **Your files:** models, fonts, logs and settings stay in the folders next to `docker-compose.yml`.
- **Update:** `git pull && docker compose up -d --build`. A restart alone isn't enough.

## Configuration

| Argument | Variable | Default |
| --- | --- | --- |
| `--host` | `VT_HOST` | `0.0.0.0` |
| `--port` | `VT_LISTEN_PORT` | `7860` |
| `--home` | `VT_HOME` | off: see [Who can use it](#who-can-use-it) |

- `VOSK_DEFAULT_MODEL`: Vosk model the first start downloads when `vosk_models/` is empty (default `vosk-model-small-en-us-0.15`; empty: none)
- `IDLE_SESSION_TIMEOUT_SECONDS`: free the memory of **stopped** sessions after this many idle seconds (default `0`: never)
- `DISCORD_BOT_TOKEN`: bot for your own sessions that leave the token empty. Never used for visitors.
- The `VT_…` limits: see [Who can use it](#who-can-use-it)

### Servers in .env

The Whisper, AI and LibreTranslate servers can be set in `.env`, so a key is never typed into the page:

| Server | Address | Key | Model |
| --- | --- | --- | --- |
| Whisper | `VT_WHISPER_HOST` | `VT_WHISPER_KEY` | `VT_WHISPER_MODEL` |
| AI model | `VT_AI_HOST` | `VT_AI_KEY` | `VT_AI_MODEL` |
| LibreTranslate | `VT_LIBRETRANSLATE_HOST` | `VT_LIBRETRANSLATE_KEY` | |

- Use the address as the container sees it, so a server that only answers at home works too.
- They are then **This site's** servers, chosen by default in your own sessions.
- `VT_AI_BODY` (optional) is the whole request to the AI server as JSON, with `__MODEL__` and `__PROMPT__` in it.
  Use it to turn off a model's thinking, which is too slow for captions: see `.env.example`.
- They come before what is typed in `main`. An empty key means the server needs none.

When a server fails, the page says so and why. The captions go on without the translation, and nothing
about it shows on your stream.

Your own sessions are logged on the page (**Session → Log**) and in `logs/`.

## Project structure

```text
voice_translator.py     Starts the web server
web.py                  The JSON API, the audio WebSocket and the OBS popout
static/                 The page: HTML, CSS and JavaScript, no build step
  page/                   its parts, main.js first
  captions.js             draws captions, on the page and in the popout

app_core.py             One session, from sound to captions
sessions.py             Making, finding and closing sessions
registry.py             What sessions share: rules, servers, places
access.py               Owner and visitors, limits, which addresses may be called
session.py              Session names
settings_schema.py      Every setting: its default, its limits, how the page shows it
settings_store.py       Saves them in settings/<name>.json

audio_input.py          The server's sound cards, at any sample rate
vad.py                  Tells speech from silence and noise
recognizers.py          Argos, Whisper, Moonshine, and the filter for made-up sentences
vosk_models.py          The Vosk models, each once in memory
live_whisper.py         Whisper requests in order, without a queue building up
translating.py          Translates on its own thread
translators.py          AI and LibreTranslate servers
captions.py             How captions look
subtitles.py            What is on screen, and for how long
transcript.py           What was said
problems.py             What is wrong with a server, in plain words
logger.py               The log

discord_source.py       Starts the Discord bridge
discord_pipeline.py     Speech recognition for each person in the call
discord_bridge/         The Discord bot (Node.js)
tests/                  pytest
```

Colours and the four themes come from `static/kk-theme.css`. `static/app.css` only uses its variables.
To add a setting, add one line to `settings_schema.py`: the page draws it.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

It takes half a minute and needs no models, sound card or servers. The Discord test runs the real
bridge with made-up speakers, and is skipped without Node.

## How it was made

As a software developer with limited Python expertise, I directed the development of Voice Translator by
iteratively prompting AI language models to generate the majority of the code. Through systematic
debugging, precise requirements and continuous validation of the output, I guided the project from
concept to a working application, and kept ownership of the problem-solving and the architecture.

## Built with

Vosk (Apache 2.0), Moonshine, Argos Translate (MIT), FastAPI (MIT), Uvicorn (BSD), discord.js,
Inter and JetBrains Mono (SIL Open Font License).

## Licence

Voice Translator is free to use, change and share under the [Apache License 2.0](LICENSE). Keep the
[NOTICE](NOTICE) file with it, so people can see where it comes from: Voice Translator by
[Kreative Kompas](https://kreative-kompas.com).
