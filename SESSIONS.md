# Sessions

A session is a name. One name is one set of settings, one transcript and one address for OBS.

- `https://<your site>/?session=my-stream` or `https://<your site>/my-stream` opens it.
- With no name you get `main`. On an [open site](./README.md#-who-can-use-it) a visitor gets a new
  private one instead, with a random name.
- The page puts the name in the address bar, so you can bookmark it.
- The same address in another tab, browser or device is the same session, also while it listens.
- On an open site a visitor's session only opens in the browser that made it. Knowing its name or
  address isn't enough. The owner can open all of them. The address for OBS shows the captions only.
- Two tabs can have two different sessions.

**Settings → Session** opens, makes and closes sessions.

## What stops a session

Closing or reloading the page doesn't. Silence doesn't either. These do:

- You press **Stop**, or the owner closes it from the list.
- The sound is really gone: microphone unplugged, sharing stopped, page closed, sound card unplugged,
  or you left the Discord call. The page says which one. Change the delay with
  **Sound → Stop when the sound is gone** (default 8 seconds, 0 never).
- A visitor's turn is over (`VT_MAX_MINUTES`).

After a reload, the microphone comes back by itself. A tab or screen has to be shared again: press
**Start**. A short network problem is bridged; sound from that moment is skipped, not replayed late.

Only one tab sends sound to a session. A second one takes over, and the first says so.

## Where it is kept

- Settings: `settings/<name>.json`. A new session of yours starts as a copy of `main`. A visitor's
  starts from the choices in `main`, without addresses or keys.
- The address for OBS (`popout_id`) is saved there too, so it works after a restart, also before
  anybody opened the page.
- The transcript is only in memory: the last 500 sentences.

A session stays in memory until it is closed. `IDLE_SESSION_TIMEOUT_SECONDS` frees *stopped* ones of
yours after a while; for visitors that is `VT_VISITOR_IDLE_MINUTES`. The settings stay saved.

## Behind a reverse proxy

Send the whole site to port 7860, with WebSockets on, and pass `Host`, `X-Forwarded-Proto` and
`X-Forwarded-For`. `/<name>` works without a rewrite rule. An older rule that turns `/<name>` into
`/?session=<name>` does no harm.
