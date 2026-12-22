# How the code is split

README.md lists every file. This is how they fit together.

```text
voice_translator.py
  web.py                what a browser may ask
    sessions.py         which session, and may this person have it
      app_core.py       one session
        registry.py     what sessions share
```

Each one only uses what is below it, so `registry.py` doesn't know about sessions being made, and
`app_core.py` doesn't know about the web.

Inside a session:

```text
sound ──> audio_queue ──> Vosk, Moonshine or Whisper ──> result_queue ──> captions
                                                              └──> translating.py
```

Every arrow is a queue with its own thread. A slow translator can't hold back the text, and a slow
speech engine can't hold back the sound.

On the page, `static/page/core.js` holds what the server said and the small helpers. The other files are
the parts you see: `choices.js`, `panel.js`, `session.js`, `listening.js`, `said.js` and `wave.js`.

## Captions

The server sends text and one piece of CSS (`captions.py`). `static/captions.js` draws them, on the page
and in the popout, so the page shows exactly what the stream shows. The CSS is sent only when it changes.

## Why there is no Gradio any more

- Gradio showed over a hundred fields at once, and sent every value to every visitor, keys included.
- It sent each update through one queue, so a slow line made the whole page stall.
- A live wave, captions while you change their look, and a phone layout weren't possible.

## Good to know

- `Dockerfile` copies every top-level `.py` file and all of `static/`, so a new file can't be forgotten.
- A value from outside only gets into a session through `settings_schema.clean()`. `captions.py` puts
  values straight into CSS, so don't go around it.
- The page never gets a saved key, only the fact that there is one.
- Calls to an address a visitor typed go through `access.public_only_session()`.
- Starting and stopping is serialized per session (`_control_lock`): Vosk objects crash the process
  when one thread deletes them while another uses them.
