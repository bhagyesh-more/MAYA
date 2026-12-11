# MAYA Phase 1 Known Limitations & Blockers

1. **Always-Running ₹0 No-Card Hosting Limitation:**
   - Free no-card PaaS hosts (Render Free, Koyeb Hobby) sleep after inactivity (e.g., 15 minutes on Render -> ~50s cold start), and Neon Free Postgres scales compute to zero after 5 minutes idle.
   - Oracle Cloud Always Free and GCP Always Free offer persistent VMs but require credit/debit card verification.
   - Cloud resources have **not** been provisioned or deployed (requires explicit owner approval and credentials).

2. **External API Credentials Not Provisioned:**
   - Live Gemini, Groq, OpenAI, and Azure Speech keys are not bundled; tests verify these adapters against deterministic `httpx.MockTransport` and `MockLLMProvider` / `MockSTTProvider`.
   - Without an external LLM/STT/TTS key, MAYA gracefully operates with `OfflineFallbackProvider`, deterministic `FastPathRouter`, and Browser Web Speech API (`SpeechRecognition` / `speechSynthesis`) fallback.

3. **pgvector Native Index vs Portable JSON Vector Storage:**
   - `MemoryItem.embedding_json` stores normalized float vectors portably in both SQLite and PostgreSQL, enabling `create_all()` and tests to run identically on both engines. Native `pgvector` `<->` SQL distance operators can be enabled in a future PostgreSQL-only migration once a managed Postgres host is selected.

4. **Controlled Self-Evolution Execution:**
   - `EvolutionService` generates specifications, branch names, protected-path security checks, and approval requests in the database. Automated `git worktree` code synthesis and live deployment require an active LLM coding key + owner approval per Section 15/20.

5. **Hardware Mic/Speaker Tests:**
   - Live PortAudio microphone/speaker scripts (`tests/test_audio_devices.py`, `tests/test_tts.py`) were not executed per Section 20 approval gates (microphone/speaker activation requires explicit owner action).
