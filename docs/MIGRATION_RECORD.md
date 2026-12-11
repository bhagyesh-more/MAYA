# MAYA Migration Record & Recovery Procedure

## 1. Baseline Protection Details

- **Baseline Branch:** `master`
- **Baseline Commit SHA:** `3e296d7f3c31f715042b27ebb2ab2c3bd78e2669` (`chore: establish protected MAYA legacy baseline`)
- **Migration Branch:** `feat/phase1-cloud-first-transformation`
- **Legacy Rollback Snapshots (Preserved Untouched):**
  `_rollback_milestone1`, `_rollback_milestone2`, `_rollback_milestone3`, `_rollback_milestone4`, `_rollback_milestone4_1`, `_rollback_milestone5`, `_rollback_milestone6`, `_rollback_milestone6_1`, `_rollback_milestone7b`, `_rollback_milestone7d`, `_rollback_milestone8a`
- **Legacy Source Preserved:** All original files under `src/`, `config/`, `main.py`, and `tests/` remain intact and runnable.

## 2. Recovery Procedure

If you ever need to revert to the exact pre-transformation baseline:

```powershell
# 1. Switch back to the untouched legacy baseline branch
git checkout master

# 2. Verify HEAD matches the protected baseline commit
git rev-parse HEAD
# Expected: 3e296d7f3c31f715042b27ebb2ab2c3bd78e2669

# 3. Verify legacy tests pass
.\venv\Scripts\python.exe -m unittest tests/test_assistant.py tests/test_conversation.py tests/test_persistent_stream.py tests/test_ring_buffer.py tests/test_wake_detector.py tests/test_wake_worker.py tests/test_command_capture.py tests/test_barrier_manager.py tests/test_wake_worker_barrier_integration.py tests/test_orchestrator.py -v
```

To inspect or restore from any historical milestone snapshot directory (e.g. `_rollback_milestone8a`), copy files from the snapshot without modifying Git history. **Never force-push or rewrite `master`.**
