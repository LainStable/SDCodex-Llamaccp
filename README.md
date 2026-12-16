# SDCodex-Llamaccp

SDCodex plugin for indexing, browsing, and downloading HuggingFace GGUF models, running `llama.cpp` (`llama-server`) with configurable options, chatting in an Obsidian Codex-themed llama.cpp UI, and exposing an internal/external OpenAI-compatible API.

## Pages
- **Models** (`pages/models.html`): Browse local GGUF models or search HuggingFace Hub GGUF repositories, view model cards, download GGUF files, configure `llama-server` load options, and load/unload models.
- **Chat** (`pages/chat.html`): llama.cpp-style streaming chat interface with conversation history, collapsible reasoning blocks, Markdown/code rendering, and sampling parameters.
- **Skills & MCP** (`pages/skills.html`): install skills from Skills Directory GitHub entries, configure MCP server entries, and choose extensions in Chat.
- **Settings** (`pages/settings.html`): Configure `llama-server` binary path, OpenAI API key, HuggingFace token, and default load options.

## OpenAI-Compatible Endpoints
- **Internal**: `http://127.0.0.1:5000/llamaccp/v1`
- **External**: `<origin>/llamaccp/v1`
- Supported routes: `/models`, `/chat/completions`, `/completions`, `/embeddings`
