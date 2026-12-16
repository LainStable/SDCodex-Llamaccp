# Llamaccp for SDCodex

Manage local GGUF models with `llama.cpp`, chat with a running model, expose OpenAI-compatible endpoints, and configure agent skills and MCP servers.

## Pages

- **Models:** Index local GGUF files, browse Hugging Face GGUF repositories, inspect model cards, download weights, set llama-server options, and load or unload a model. Star models to pin them at the top of the local list. Favorites are stored in the mounted Llamaccp configuration and survive plugin updates; existing browser favorites migrate when the page is next opened.
- **Chat:** Stream conversations through the loaded model, manage chat history and generation settings, and select installed skills or configured MCP servers for a conversation.
- **Skills & MCP:** Browse paginated NVIDIA Agentic Tools skills and the official MCP Registry, install compatible entries, add manual skills or MCP server definitions, and review SkillSpector scan results before approving a skill installation. Other catalogs such as skills.sh, Glama, and Smithery are linked as discovery sources.
- **Settings:** Configure the llama-server executable, Hugging Face token, API key, model directories, extension storage directory, and default server options.

## Endpoints

The plugin provides an OpenAI-compatible interface:

- Internal: `http://127.0.0.1:5000/llamaccp/v1`
- External: `<SDCodex origin>/llamaccp/v1` (or the configured external port)
- Routes: `/models`, `/chat/completions`, `/completions`, and `/embeddings`

The API key can be configured in plugin settings. Keep externally exposed endpoints protected by an API key and network controls.

## Persistent storage

- `LLAMACPP_MODELS` — primary downloaded GGUF models (`./llamaccp_models` → `/data/llamaccp_models`).
- `LLAMACPP_MODELS_SECONDARY` — optional additional read-only model directory.
- `LLAMACPP_OLLAMA_MODELS` — optional Ollama model store for indexing compatible GGUF files.
- `LLAMACPP_CONFIG` — server settings, API key, Hugging Face token, and pinned model favorites (`./llamaccp_config` → `/data/llamaccp_config`).
- `LLAMACPP_EXTENSIONS` — installed skills and MCP configuration (`./llamaccp_extensions` → `/data/llamaccp_extensions`).

Back up the mounted directories to preserve downloaded files and plugin configuration across reinstalls. In Docker, model-provider URLs must be reachable from the container; `127.0.0.1` refers to the container itself.

Install or update Llamaccp from the SDCodex Plugin Hub. SkillSpector scans are static and run before install approval; review the report and approve installation explicitly.
