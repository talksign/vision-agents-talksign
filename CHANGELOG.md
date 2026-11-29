# Changelog

## 0.1.0 (unreleased)

- Requires `talksign>=0.2.0`: the avatar's idle loop is fetched at start (one free call), so the avatar
  appears as soon as its idle clip has downloaded (about 3 s after start in staging tests; plain background
  until then).
- First release: `TalksignAvatarPublisher` video publisher that signs the agent's replies with a Talksign
  Echo 2.0 avatar (TTS or LLM text, idle loop, barge-in stops signing). Targets Vision Agents 0.6.9.
