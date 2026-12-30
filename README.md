# P.R.I.M.E
**Personal Real-time Intelligence with MultiModal Engagement**

What JARVIS is to Tony, PRIME is to me.

Prime is a voice-native, always-on personal assistant system that runs entirely on my server. I talk to it naturally, it thinks, reflects, acts (uses tools), observes x N, and talks back, in realtime. The client (browser, python script, or an MCU like esp32-s3), is trivially simple (dumb). It captures mic audio, streams it up, receives PCM back, and plays it. No on-device compute, no dependencies, no logic. Everything that matters runs server-side.

---

## Architecture Overview

```
Client - browser / ESP32 / py-client.py
   │  raw PCM / WebRTC
   ▼
Server - signalling, lifecycle (startup/shutdown), session start_session/stop_session
   │
   ▼
AgentPipeline
   │
   ├─ SpeechEnhancer        raw float32 → enhanced float32 + VAD signal (ai-coustics quail-vf-2.3)
   ├─ SpeechToText          enhanced int16 bytes → transcript chunks (Gnani prisma-v3.0)
   ├─ SmartTurnAnalyzer     vad end → end-of-turn prediction (pipecat-ai/smart-turn v3.2 ONNX)
   ├─ Agent                 transcript → LLM stream + tool execution (OpenAI SDK / OpenRouter)
   │    ├─ AgentContext     system prompt, message history, session
   │    ├─ ToolRegistry     native + MCP tools, validation + execution
   ├─ TextToSpeech          text chunks → raw PCM audio
   │
   ▼
AgentAudioTrack - pcm → rtp packets → client (with 20ms pacing)
```

The pipeline is comprised of a set of async loops, each owning a bounded queue. Data flows one-way through each stage. No shared mutable state between loops except the `barge_in` event and `AgentState`, which are the two intentional synchronisation points.

---

## Metrics

Every turn emits a single structured `[Metrics]` line in `.logs/` (with millisecond timestamps):

```
[Metrics] turn=2 | eou=1385ms | commit=271ms smart_turn=270ms llm_ttft=817ms llm_chunk=944ms tts_ttfb=169ms | p50=1559ms p95=1716ms
```

Measured stages per turn: `smart_turn` (ONNX inference), `commit` (VAD end → turn committed), `llm_ttft` (first token), `llm_chunk` (commit → first speakable clause), `tts_ttfb` (first text → first PCM), and `eou` (VAD end → first audio queued) with rolling session `p50` / `p95`.

### Benchmarks (4-Core CPU, Live WebRTC Sessions)

All numbers are measured directly from `.logs/` after `n` chat turns
> before streaming + reasoning off, the initial LLM call alone took **~9 s**.

| Metric | Before (`n=4`) | After (`n=18`) | Change | Best |
|---|---:|---:|---:|---:|
| **EOU → first audio** (`eou`) | `3294 ms` p50 / `6389 ms` p95 | **`1727 ms` p50 / `2492 ms` p95** | **−48% p50 / −61% p95** | **`1232 ms`** |
| **VAD end → commit** (`commit`) | `758 ms` p50 / `1207 ms` p95 | **`368 ms` p50 / `527 ms` p95** | **−51% p50 / −56% p95** | **`283 ms`** |
| **STT tail past turn-detection** | — | **`3 ms` p50** | hidden | **`1 ms`** |
| **SmartTurn ONNX** (`smart_turn`) | `314 ms` p50 | **`303 ms` p50** | −3% | **`281 ms`** |
| **TTS TTFB** (`timbre-v3.0`, persistent WS) | `594 ms` p50 / `1407 ms` p95 | **`127 ms` p50 / `565 ms` p95** | **−79% p50 / −60% p95** | **`104 ms`** |
| **LLM TTFT** (`llm_ttft`) | `1788 ms` p50 / `4372 ms` p95 | **`947 ms` p50 / `1714 ms` p95** | **−47% p50 / −61% p95** | **`765 ms`** |

*Pipeline optimizations alone drove the drop from `3.29 s → 1.76 s` p50 on the same free-tier LLM (`n=15` chat turns), later i switched to `deepseek-v4.1-flash-1214` with `provider.sort="latency"` but that mainly tightened `p95` tail latency.*

**Highlights:**
- **−61% tail EOU latency (`p95`)** and **−48% median (`p50`)**: `6389 → 2492 ms` p95, `3294 → 1727 ms` p50 (best **`1232 ms`**, down from ~9 s pre-streaming)
- **−79% median TTS TTFB**: `594 → 127 ms` p50 (best **`104 ms`**) via persistent WebSocket reuse and background barge-in re-warming (after fixing gnani's undocumented double `type: "complete"` response frame).
- **−51% median commit latency**: `758 → 368 ms` p50 with only **`3 ms` median STT wait** past turn-detection (`min_silence_ms=150`, background SmartTurn with `intra_op_num_threads=2` + load warmup).

---

## Current Stack

| Layer | Technology |
|---|---|
| Transport | WebRTC — `aiortc` + `av` |
| Speech enhancement + VAD | ai-coustics `quail-vf-2.3-s-16khz` (`aic-sdk` v4) |
| STT | Gnani `prisma-v3.0` (`gnani-vachana`) |
| End-of-turn detection | `pipecat-ai/smart-turn-v3.2` (ONNX Runtime) |
| LLM | `openai` AsyncOpenAI (OpenRouter compatible, streaming) |
| TTS | Gnani `timbre-v3.0` (`websockets`, persistent) |
| Memory | `mem0ai` (`store_memory` / `recall_memory` tools) |
| External tools | MCP v2 (`mcp` + `httpx2`) |
| Server | FastAPI + uvicorn |

---

## Running

```bash
uv sync
uv run uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Optional Python client dependencies:

```bash
uv sync --group client
```

Once it's up and running, open up [web client](http://127.0.0.1:8000/), or run the [python client](.assets/clients/py-client.py) via,
```
uv run python assets/clients/py-client.py
```
---

## Voice Pipeline in Detail

### Enhancement + VAD

Raw float32 PCM from the client is resampled and buffered into exact 1D 320-sample (20 ms) blocks before going into `SpeechEnhancer`. It runs the ai-coustics `quail-vf-2.3-s-16khz` model (via `aic-sdk` v4), which does noise suppression, primary speaker isolation, and voice activity detection all in one pass.
The VAD is based on the *enhanced* signal's energy (`EnergyVadContext`), making it substantially more accurate and stable than running VAD on raw mic audio.

Three [parameters](https://docs.ai-coustics.com/guides/voice-activity-detection#vad-parameters) tune the VAD behaviour (durations are in seconds):
- `SpeechHoldDuration` (`VAD_SPEECH_HOLD_S`): how long VAD stays active after signal drops.
- `MinimumSpeechDuration` (`VAD_MIN_SPEECH_S`): how long speech needs to be present in the audio signal before the VAD considers it speech.
- `Sensitivity` (`VAD_SENSITIVITY`): energy threshold.

The enhancer yields `(float32_array, vad_bool)` per chunk. The float32 array flows into the turn buffer for SmartTurn; it's separately clipped, cast to int16, and forwarded to STT.

### SpeechToText

Gnani `prisma-v3.0` (via `gnani-vachana`'s `GnaniSTTStreamClient`) handles transcription over a persistent WebSocket with automatic reconnect backoff and tuned low-latency silence detection (`min_silence_ms=150`, `min_speech_ms=80`, `min_segment_ms=150`, `idle_timeout_sec=300`). Transcripts that arrive during `RESPONDING` are silently discarded.

### Turn-Taking

Turn detection is a two-stage pipeline driven by the enhancer's energy-based VAD:

On **VAD START**, PRIME cancels any in-flight SmartTurn check, transitions to `LISTENING`, and starts collecting that turn's audio frames.

On **VAD END**, those frames are concatenated and passed to SmartTurn (`pipecat-ai/smart-turn-v3.2`, ONNX) in a background task so audio keeps flowing to STT uninterrupted. SmartTurn predicts whether the user has finished their thought, meaning whether the utterance is linguistically complete — using intonation, grammar, and acoustic cues. If incomplete, PRIME keeps waiting and tries again on the next VAD end with more audio. If complete, it arms `turn_complete` and commits as soon as the final transcript chunk arrives from STT in `stt_loop`(handling either arrival order so there's no race condition). No fixed sleep windows, no fragile timers.

### Barge-in

When VAD START fires while the pipeline is in `RESPONDING` state, it's a barge-in. The pipeline immediately flushes the TTS output queue, flushes the RTP track, sets the `barge_in` event (which the agent and TTS loops both check), resets the turn buffer, and transitions to `LISTENING`. The TTS client closes and re-warms its persistent WebSocket in the background so the next turn avoids a cold handshake. The agent checks `barge_in` before every LLM call, while streaming tokens, after every LLM response, and between tool calls, so it can abort at the earliest safe point.

There's one subtle correctness detail: when a barge-in hits mid-tool-chain, any incomplete `tool_calls` / `tool` entries after the last user message are rolled back before the next turn. Without this, the message history would contain a tool call with no following tool result, which causes an API error.

### TextToSpeech

Gnani `timbre-v3.0` runs over a single pre-warmed persistent WebSocket (`websockets`) streaming raw 16 kHz linear PCM. Each request waits for Gnani's second envelope-closing `complete` frame (carrying `request_id`) before sending the next utterance, keeping sequential chunks aligned across turns with zero extra TLS/WS handshakes.

---

## Agent

The agent is a `while True` ReAct loop over the streaming `AsyncOpenAI` SDK (pointed at OpenRouter by default, with `provider.sort="latency"`). On each user turn it reflects on the user request, handles tool calls, observes results, and repeats until `finish_reason != "tool_calls"`. Content chunks are sanitized (markdown/emoji stripped) and yielded to TTS as clauses finish so speech starts while the LLM is still generating.

### Context

`AgentContext` builds and maintains the full message list:

- **System prompt** is constructed per session from several sources: bootstrap markdown files (`IDENTITY.md`, `USER.md`, `AGENTS.md`) loaded from `WORKSPACE_DIR` (`.agents/`), the skills catalog, and a runtime identity block (OS, hostname, timezone, paths). Long-term user memory is fetched lazily via `store_memory` / `recall_memory` tools (`mem0`).
- **User messages** are wrapped with a timestamp before being added, as part of runtime context, which I suppose should be later extended.
- **Tool call/result pairs** are appended correctly as the agent executes (serialized as plain dicts).
- **Session persistence** via in-memory messages throughout the system's lifetime, once initiated and recycled across reconnects.
- Context window is bounded: only the last `AGENT_MAX_MESSAGES` messages are sent to the LLM per turn.

### Tools

`ToolRegistry` loads both native tools (`calculate`, `store_memory`, `recall_memory`, `get_system_info`, `run_shell_command`) and external tools from connected MCP servers. Each tool defines its name, description, and JSON Schema parameters. The registry handles schema-driven type casting (so the LLM passing `"true"` for a boolean doesn't break things) and parameter validation before execution.

**MCP Client**: connects to any MCP servers declared in `.agents/mcp_servers.json` (stdio or Streamable HTTP via `mcp` v2 + `httpx2`), wraps their tools as native `Tool` instances, and registers them on startup.

### Skills

A skill is a directory under `.agents/skills/` containing a set of [AgentSkills](https://agentskills.io/). The skill catalog is built during system prompt construction and appended to it as a separate section. The agent reads individual skills dynamically/lazily when it decides to use one, keeping the system prompt lean regardless of how many skills are installed.

---

## Transport

`AgentAudioTrack` is a custom `AudioStreamTrack` that paces outgoing PCM at strict 20ms RTP intervals. Without pacing, an agent response that synthesises several seconds of audio all at once would burst the full payload in rapid successive packets, most of which would be dropped or cause glitching on the client. With pacing, the track sleeps between frames to match real-time playback rate, regardless of how fast TTS produces audio.

The track also exposes a `playback_done` event, which the pipeline waits on after the last TTS chunk before transitioning back to `IDLE`. This ensures the state machine only moves on after the client has actually finished playing the response, not just after the server has finished synthesising it. (This is a very key thing for the agent state)

---

## Why Client-Server / WebRTC over On-Device Execution

- The client is intentionally trivial, and that's the point, i mean, no model weights, logic, dependencies, nothing, just a dumb piece of hardware.

- Running everything server-side means compute is unconstrained, every component can be fully self-hosted! Bigger LLM, better TTS model, heavier enhancement, none of it affects the client; clients reflect any changes on the server instantly.

- The client becomes replaceable. Browser, ESP32, phone, a custom PCC.. doesn;t matter. they're all the same thing, as long as it can do: mic -> WebRTC -> speaker. Multiple clients can connect and share the same continuous context, because the context lives on the server (when a new client connects, it cleanly replaces the previous peer while keeping conversation history intact).

- Session continuity is trivial. Memory, conversation history, tools, all stay server-side. Can pick up a conversation from the browser, continue it from a hardware pin across the room. On-device I'd have to solve the syncing problem.

- Apparently, this is also how commercial AI pins and smart wearables are architected. The device captures and plays audio; the intelligence is a network call. The meaningful difference here is that the server is mine, the compute, the data, and the pipeline are all mine.

- WebRTC gives free NAT traversal via Google's STUN servers (hehe), so Prime is reachable from outside my local network.
