# Quick start

## With Docker

```bash
echo "VT_HOME=true" > .env   # only you or your home; a public site: see README.md, "Who can use it"
docker compose up -d --build
```

Open `http://localhost:7860`. The first start downloads a small English model.

## Without Docker

```bash
./setup.sh            # Windows: setup.bat
source venv/bin/activate
python download_vosk_models.py --lang en-us --small   # speech, about 40 MB
python download_argos_model.py en es                  # translation, optional
python voice_translator.py --home                     # Windows: start.bat
```

Open `http://localhost:7860`.

## First time

1. **Listen to**: your microphone, a tab or screen, a Discord call, or a sound card in the server
2. **Speech engine**: Vosk works right away, Whisper is more accurate and needs a server
3. **Spoken language**: what the chosen engine knows
4. **Translate to**: a language, or don't translate
5. **Start**

A browser only gives a microphone to `https://` pages and to `localhost`.

## In OBS

1. Copy the address under **Put it on your stream**
2. Add a **Browser** source and paste it
3. Choose a look under **Settings → Captions**

## Next

- [README.md](./README.md): everything else, also how to leave it open to everyone
- [CONFIG_EXAMPLES.txt](./CONFIG_EXAMPLES.txt): ready-to-use setups
- [TROUBLESHOOTING.md](./TROUBLESHOOTING.md): when something doesn't work
