# P.R.I.M.E
**Personal Real-time Intelligence with MultiModal Engagement**

What JARVIS is to Tony, PRIME is to me.

Prime is a voice-native, always-on personal assistant system that runs entirely on my server. I talk to it naturally, it thinks, reflects, acts (uses tools), observes x N, and talks back, in realtime. The client (browser, python script, or an MCU like esp32-s3), is trivially simple (dumb). It captures mic audio, streams it up, receives PCM back, and plays it. No on-device compute, no dependencies, no logic. Everything that matters runs server-side.

---

## Architecture Overview

```
Client - browser / ESP32 / test_client.py
   │  raw PCM / WebRTC
   ▼
Server - signalling, lifecycle (startup/shutdown), session start_session/stop_session)
   │
   ▼
AgentPipeline
   │
   ├─ SpeechEnhancer        raw float32 → enhanced float32 + VAD signal (ai-coustics quail-vf)
   ├─ SpeechToText          enhanced int16 bytes → transcript chunks
   ├─ SmartTurnAnalyzer     vad end → end-of-turn prediction (pipecat-ai/smart-turn ONNX)
   ├─ Agent                 transcript → LLM stream + tool execution
   │    ├─ AgentContext     system prompt, message history, session
   │    ├─ ToolRegistry     auto-discovery + validation + execution
   ├─ TextToSpeech			text chunks → PCM audio                          
   │
   ▼
AgentAudioTrack - pcm → rtp packets → client (with 20ms pacing)
```

The pipeline is comprised of set of async loops, each owning a bounded queue. Data flows one-way through each stage. No shared mutable state between loops except the `barge_in` event and `AgentState`, which are the two intentional synchronisation points.

---

## Voice Pipeline in Detail

### Enhancement + VAD

Raw float32 PCM from the client goes into `SpeechEnhancer` first. It runs the ai-coustics `quail-vf-2.1-s-16khz` model, which does noise suppression, primary speaker isolation, voice activity detection all in one pass.
The VAD is based on the *enhanced* signal's energy, making it substantially more accurate and stable than running VAD on raw mic audio.

Three [parameters](https://docs.ai-coustics.com/guides/voice-activity-detection#vad-parameters) tune the VAD behaviour:
- `SpeechHoldDuration`: how long VAD stays active after signal drops. 
- `MinimumSpeechDuration`: how long speech needs to be present in the audio signal before the VAD considers it speech.
- `Sensitivity`: energy threshold.

The enhancer yields `(float32_array, vad_bool)` per chunk. The float32 array flows into the turn buffer for SmartTurn; it's separately clipped, cast to int16, and forwarded to STT.

### SpeechToText

Sarvam `saaras:v3` handles transcription over a persistent WebSocket. Its own VAD signals are disabled, the enhancer owns that. The STT loop receives transcript strings and accumulates them into `full_user_query` *ONLY* when the pipeline is in `LISTENING` state. Transcripts that arrive during `RESPONDING` are silently discarded.

### Turn-Taking 

Turn detection is a two-stage pipeline driven by the enhancer's energy-based VAD:

On **VAD START**, PRIME transitions to LISTENING and starts collecting that turn's audio frames.

On **VAD END**, those frames are concatenated passed to SmartTurn (pipecat-ai/smart-turn-v3, ONNX), which predicts whether the user has finished their thought, meaning whether the utterance is linguistically complete, using intonation, grammar, and acoustic cues. If incomplete, PRIME keeps waiting, and try agin on next VAD end with more audio. If complete, it arms a commit flag (turn_complete) and waits for the final transcript chunk from STT to arrive n `stt_loop` before sending the query to the agent, eliminating the race condition where a commit fires before the transcription even arrived. No fixed sleep windows, no fragile timers.

### Barge-in

When VAD START fires while the pipeline is in `RESPONDING` state, it's a barge-in. The pipeline immediately flushes the TTS output queue, flushes the RTP track, sets the `barge_in` event (which the agent and TTS loops both check), resets the turn buffer, and transitions to `LISTENING`. The agent checks `barge_in` before every LLM call, after every LLM response, and between tool calls, so it can abort at the earliest safe point.

There's one subtle correctness detail: when a barge-in mid-tool-chain is detected, any `tool_calls` entries are stripped from the last assistant message before the next turn. Without this, the message history would contain a tool call with no following tool result, which causes an API error.

---

## Agent

The agent is a `while True` ReAct loop over litellm. On each user turn it reflects on user request, handles tool calls, observes results, and repeats until `finish_reason == "stop"`.

### Context

`AgentContext` builds and maintains the full message list:

- **System prompt** is constructed once at startup from several sources: a runtime identity block (OS, hostname, timezone), a set of bootstrap markdown files (`AGENTS.md`, `USER.md`, `IDENTITY.md`) loaded from the workspace, skills section, and a user memory block fetched from `mem0` at startup.
- **User messages** are wrapped with a timestamp before being added, as part of runtime context, which I suppose should be later extended.
- **Tool call/result pairs** are appended correctly as the agent executes.
- **Session persistence** via in-memory messages throughout system's lifetime, once initiated and recycled throughout.
- Context window is bounded: only the last N messages are sent to the LLM per turn.

### Tools

`ToolRegistry` loads both native tools and as well as external tools from connected MCP servers. Each tool defines its name, description, and JSON Schema parameters. The registry handles schema-driven type casting (so the LLM passing `"true"` for a boolean doesn't break things) and parameter validation before execution.

**MCP Client**: connects to any MCP servers declared in `workspace/mcp_servers.json`, wraps their tools as native `Tool` instances, and registers them on startup.

### Skills

A skill is a directory under `workspace/skills/` containing a set of [AgentSkills](agentskills.io/). Skill catalog was built during system prompt construction and appended to it as a separate section. The agent reads individual skills, dynamically/lazily via, when it decides to use one, keeping the system prompt lean regardless of how many skills are installed.

---

## Transport

`AgentAudioTrack` is a custom `AudioStreamTrack` that paces outgoing PCM at strict 20ms RTP intervals. Without pacing, an agent response that synthesises several seconds of audio all at once would burst the full payload in rapid successive packets, most of which would be dropped or cause glitching on the client. With pacing, the track sleeps between frames to match real-time playback rate, regardless of how fast TTS produces audio.

The track also exposes a `playback_done` event, which the pipeline waits on after the last TTS chunk before transitioning back to `IDLE`. This ensures the state machine only moves on after the client has actually finished playing the response, not just after the server has finished synthesising it. (This is very key thing for the agent state)

---

## Why Client-Server / WebRTC over On-Device Execution

- The client is intentially trivial, and that's the point, no model weight, logic, dependencies, nothing, just a dumb piece of hardware.

- Running everything server-side means compute is unconstrained, every component can be fully self-hosted! Bigger LLM, better TTS model, heavier enhancement, none of it affects the client, actually clients reflects any chnges in server instantly.

- The client becomes replaceable. Browser, ESP32, phone, a custom PCB, they're all the same thing, until it can do: mic → WebRTC → speaker. Multiple clients can connect simultaneously and share the same continuous context, because the context lives on the server.

- Session continuity is trivial. Memory, reminders, cron jobs, conversation history, all stays server-side. can pick up a conversation from the browser, continue it from a hardware pin across the room. On-device I'd have to solve syncing problem.

- Apparentky, this is also how commercial AI pins and smart wearables are architectured. The device captures and plays audio; the intelligence is a network call. The meaningful difference here is that the server is mine, the compute, the data, and the pipeline are all self-hosted.

- WebRTC gives free NAT traversal via Google's STUN server (haha), so Prime is reachable from outside my local network.

---

## Current Stack

| Layer | Technology |
|---|---|
| Transport | WebRTC — aiortc |
| Speech enhancement + VAD | ai-coustics `quail-vf-2.1-s-16khz` |
| STT | Sarvam `saaras:v3` |
| End-of-turn detection | pipecat-ai/smart-turn v3 (ONNX) |
| LLM | litellm |
| TTS | Smallest AI Lightning |
| Memory | mem0 |
| External tools | MCP |
| Server | FastAPI + uvicorn |

---
