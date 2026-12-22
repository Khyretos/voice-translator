# Servers and prompts

Leave everything empty and it works with any server that speaks the OpenAI way: Ollama, vLLM, LM Studio,
OpenAI, and most Whisper servers. The rest of this page is for servers that work differently.

To keep an address and key out of the page, set them in `.env`: see
[Servers in .env](./README.md#servers-in-env).

## AI model

**Settings → Translation → AI model**

- **Server address**: without `/v1/chat/completions`, that is added. An address that already ends in
  `/chat/completions` is used as it is.
- **Key**: empty for Ollama and most servers at home. Changing the address removes the saved key, so it
  never goes to another server.
- **Model**: the name as the server knows it.

Under **Custom prompt and request**. The grey text in a field is what is used when it is empty.

| Field | What to put there |
| --- | --- |
| Prompt | Your own instruction, with `{source_lang}`, `{target_lang}` and `{text}` |
| Full address | For a server with another path. Used as it is |
| Request (JSON) | The whole request. `__MODEL__` and `__PROMPT__` are filled in |
| Where the text is in the answer | A path, like `choices.0.message.content` |

A prompt, request or path that can't work is skipped: the log says so and the standard one is used.

The standard request:

```json
{
  "model": "__MODEL__",
  "messages": [{"role": "user", "content": "__PROMPT__"}],
  "temperature": 0.3,
  "max_tokens": 500
}
```

## Whisper

**Settings → Speech → Whisper**, and **Settings → Translation → Whisper** for translating straight to
English. They can be two different servers.

- **Server address**: `/audio/transcriptions` or `/audio/translations` is added, so it usually ends in `/v1`.
- **Full address** (under Fine-tuning): for a server with another path. Used as it is.
- **Where the text is in the answer**: a path, like `result.text`. The limits for silence, confidence and
  repetition then don't apply, because such an answer doesn't have those numbers.

## When it fails

The page says what is wrong: the server can't be reached, is too slow, refuses the key, or doesn't know the
model. The captions go on without the translation.
