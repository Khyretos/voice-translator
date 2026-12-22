# Better recognition

## Which engine

| Engine | Good at | Keep in mind |
| --- | --- | --- |
| Whisper | The fewest mistakes, 99 languages, guesses the language | Needs a server, best with a graphics card |
| Vosk | Speed, works on almost any computer | One language per model; big models need several GB of memory |
| Moonshine | Light and quick | 8 languages, not for Discord calls |

## Set the sound first

**Settings → Sound → Test the sound**, and speak. The bar should pass the marker while you talk and stay
under it when you don't. **Counts as speech from** moves the marker. This helps more than any other setting.

## Fixing a problem

| What you see | Try this |
| --- | --- |
| Sentences are cut in two | **Pause that ends a sentence** higher, 400 to 600 ms |
| Captions come late | The same setting lower, or **Longest piece** lower (Whisper) |
| Knocks and coughs become words | **Ignore sounds shorter than** higher |
| "Thank you" or "Subscribe" when nobody talks | Move the marker up. Then, for Whisper: **No-speech limit** lower, to 0.4 |
| The same words again and again | **Use the previous sentence** off (Whisper, it is off by default) |
| Names are always wrong | Put them in **Starting prompt** (Whisper) |
| Words are fine, the translation isn't | Use an AI model, or a better one |

## Is the Whisper server fast enough?

**Session → Log** shows lines like `Whisper final: 2.8s audio in 0.41s`. When the second number is often
larger than the first, the server is slower than speech. Use a smaller model, like `large-v3-turbo` or
`medium`, or a graphics card. **Fast decoding** should be on.

The captions never fall behind for long: when a server or computer is too slow, old sound is skipped so
that you read what is said now.

## What happens to the sound

1. Noise is taken out, and only pieces with real speech go on. A single loud knock doesn't count.
2. Long speech is cut at a quiet moment, so text appears while somebody keeps talking.
3. Whisper gets one request at a time, in order. Words in progress are asked for only when it is free.
4. Every piece Whisper returns is checked against the limits you set, also when the server ignores them.
5. Sentences that Whisper is known to make up, like subtitle credits, are left out.
6. The text shows at once. The translation is filled in when it is ready.
