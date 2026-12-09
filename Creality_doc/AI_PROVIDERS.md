# BYOK AI providers (OpenRouter / Pollinations)

CrealityPrint can use three AI backends. Creality cloud remains the default;
OpenRouter and Pollinations are opt-in, API-key ("BYOK") providers configured
in **Preferences → AI / Models**.

## Provider matrix

Resolution order per feature: feature-specific setting → general default
(`ai_provider`) → Creality cloud. `api_key` and `byok` are aliases for
`openrouter`.

| Feature | Setting key | Creality | OpenRouter | Pollinations | Disabled |
|---|---|---|---|---|---|
| AI chat (`chat`, `parameter_diff`) | `ai_chat_provider` | CxAgent remote | Native chat + tools | Unsupported (explicit error) | Off |
| AI cloud recommendations (`cloud`, `support`, `zseam`) | `ai_cloud_provider` | Creality cloud (login required) | Per-part support/Z-seam recommendations | Generation entry point | Off |
| Print monitor (`print_monitor`) | `ai_print_monitor_provider` | Unsupported | Vision failure analysis | Unsupported | Off |
| Creation (`creation`, `model_generation`) | `ai_creation_provider` | Enhancement unsupported (original prompt used) | Prompt enhancement | Text/image-to-3D generation | Off |

Unsupported combinations fail with an explanatory message instead of silently
falling back to a different backend than the one selected.

## Credentials and environment variables

API keys are stored in the OS credential store when available (Windows
Credential Manager, macOS Keychain, Linux Secret Service via libsecret). On
Linux builds without libsecret they fall back to owner-only files
(`0600` in a `0700` directory under `<data_dir>/ai-secrets/`) — plaintext at
rest protected only by filesystem permissions, so prefer a real keychain.
Secrets are never written to the shared AppConfig file, and are scrubbed from
logs, errors, and tool results.

Environment variables (used when the corresponding Preferences field is empty):

| Variable | Used for |
|---|---|
| `OPENROUTER_API_KEY` | OpenRouter API key |
| `OPENROUTER_MODEL` | Default OpenRouter model |
| `OPENROUTER_BASE_URL` | OpenRouter-compatible endpoint (HTTPS, or HTTP on loopback) |
| `POLLINATIONS_API_KEY` | Pollinations API key |
| `POLLINATIONS_BASE_URL` | Pollinations endpoint (default `https://gen.pollinations.ai`) |
| `POLLINATIONS_3D_MODEL` | Default Pollinations 3D model |

Custom base URLs must use HTTPS (HTTP only for `localhost`/`127.0.0.1`/`::1`);
embedded credentials, queries, and fragments are rejected.

## What data leaves the machine

Only when the relevant feature/provider is selected:

- **Chat (OpenRouter):** your messages, the serialized scene context supplied
  by the chat page (truncated), up to six inline rendered-view images found
  in that context, and tool results returned to the model.
- **AI cloud recommendations (OpenRouter):** per-part metadata (name,
  triangle/vertex counts, watertight status, bounding box, current support
  settings), relevant print settings, and up to twelve rendered views. The
  project/3MF file itself is **not** uploaded on this path.
- **Print monitor (OpenRouter):** one camera frame plus a small print-state
  JSON per analysis. Monitoring is notify-only; it never controls the printer.
- **3D generation (Pollinations):** the prompt (enhanced via OpenRouter first
  only if you enable prompt enhancement and the creation provider resolves to
  OpenRouter) and any reference image URL/data URL you supply.
- **Creality cloud:** unchanged from upstream behavior.

Model outputs are treated as untrusted: structured results are schema- and
value-validated before anything is applied, model-supplied confirmation,
dispatch, force, or print-start flags are stripped, and actions that mutate
the scene or the printer require a native confirmation dialog. Direct print
start from a model request requires a separate physical-safety confirmation.

## Models

Use **Fetch / Test** in Preferences to test the OpenRouter connection and
assign models by capability (tools/vision/JSON/context length) to each
feature field. `openrouter_fallback_models` accepts a comma-separated list
tried when the primary model is unavailable. `openrouter_max_tokens` and
`openrouter_temperature` set generation defaults for chat/agent requests.

## Localization

New UI strings use `_L(...)`. Regenerate the template with:

```sh
xgettext --keyword=L --keyword=_L --keyword=_u8L --keyword=_L_ZH \
  --keyword=L_CONTEXT:1,2c --keyword=_L_PLURAL:1,2 --add-comments=TRN \
  --from-code=UTF-8 --no-location --boost \
  -f localization/i18n/list.txt -o localization/i18n/CrealityPrint.pot
./run_gettext.sh --full   # merge into .po files and rebuild .mo bundles
```
