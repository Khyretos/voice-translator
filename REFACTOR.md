# How the code is split

`voice_translator.py` once held everything, about 4,500 lines with a Gradio interface. Now:

- The parts that stand on their own each have a file: `vad.py`, `subtitles.py`, `recognizers.py`,
  `translators.py`, `live_whisper.py`, `audio_input.py`, `discord_*.py`, `settings_store.py`.
- `app_core.py` ties them together: one `VoiceTranslatorApp` per session, and the list of sessions.
- `web.py` is all there is between the browser and the app.
- `static/` is the page. Plain HTML, CSS and JavaScript, no build step and nothing from other sites.
- `settings_schema.py` describes every setting once. Defaults, checks, saving and the settings panel
  all come from it.
- `access.py` decides who may do what on an open site.

## Why there is no Gradio any more

- Gradio showed over a hundred fields at once, and sent every value to every visitor, keys included.
- It sent each update through one queue, so a slow line made the whole page stall.
- A live wave, captions while you change their look, and a phone layout weren't possible.

## Good to know

- `Dockerfile` copies every top-level `.py` file and `static/`, so a new module can't be forgotten.
- A value from outside only gets into a session through `settings_schema.clean()`. Captions and the
  popout put values straight into CSS, so don't go around it.
- The page never gets a saved key, only the fact that there is one.
- Calls to an address a visitor typed go through `access.public_only_session()`.
- Starting and stopping is serialized per session (`_control_lock`): Vosk objects crash the process
  when one thread deletes them while another uses them.
