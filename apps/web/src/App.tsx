import React, { useEffect, useState } from "react";
import { clearTokens, getAccessToken, mayaApi, setTokens } from "./api";
import type {
  ApprovalItem,
  ChatMessageItem,
  ConversationItem,
  DeviceItem,
  LanguageCode,
  MemoryEntry,
  ProviderHealthItem,
  TaskItem,
} from "./types";
import {
  recognizeOnceViaBrowser,
  speakTextOrAudio,
  stopSpeaking,
  supportsBrowserSpeechRecognition,
} from "./voice";

type Tab = "chat" | "memory" | "tasks" | "approvals" | "devices" | "settings";

export function App() {
  const [authed, setAuthed] = useState<boolean>(Boolean(getAccessToken()));
  const [username, setUsername] = useState("owner");
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);

  const [tab, setTab] = useState<Tab>("chat");
  const [language, setLanguage] = useState<LanguageCode>("en");
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const [voiceNote, setVoiceNote] = useState<string | null>(null);

  const [memories, setMemories] = useState<MemoryEntry[]>([]);
  const [memInput, setMemInput] = useState("");
  const [memCategory, setMemCategory] = useState("fact");

  const [tasks, setTasks] = useState<TaskItem[]>([]);
  const [taskTitle, setTaskTitle] = useState("");

  const [approvals, setApprovals] = useState<ApprovalItem[]>([]);
  const [devices, setDevices] = useState<DeviceItem[]>([]);
  const [newDeviceName, setNewDeviceName] = useState("");
  const [enrolledToken, setEnrolledToken] = useState<string | null>(null);

  const [providers, setProviders] = useState<ProviderHealthItem[]>([]);
  const [auditEvents, setAuditEvents] = useState<Array<Record<string, unknown>>>([]);

  async function loadDashboard() {
    try {
      await mayaApi.me();
      const [cRes, mRes, tRes, aRes, dRes, pRes] = await Promise.all([
        mayaApi.listConversations(),
        mayaApi.listMemories(),
        mayaApi.listTasks(),
        mayaApi.listApprovals(),
        mayaApi.listDevices(),
        mayaApi.getProviders(),
      ]);
      setConversations(cRes.conversations);
      setMemories(mRes.memories);
      setTasks(tRes.tasks);
      setApprovals(aRes.approvals);
      setDevices(dRes.devices);
      setProviders(pRes.llm);
      if (cRes.conversations.length > 0 && !activeConvId) {
        setActiveConvId(cRes.conversations[0].id);
      }
    } catch {
      setAuthed(false);
    }
  }

  useEffect(() => {
    if (authed) {
      void loadDashboard();
    }
  }, [authed]);

  useEffect(() => {
    if (authed && activeConvId) {
      void mayaApi.getMessages(activeConvId).then((r) => setMessages(r.messages)).catch(() => {});
    }
  }, [authed, activeConvId]);

  async function handleLogin(e: React.FormEvent) {
    e.preventDefault();
    setAuthError(null);
    try {
      const tok = await mayaApi.login(username, password);
      setTokens(tok.access_token, tok.refresh_token);
      setPassword("");
      setAuthed(true);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Login failed");
    }
  }

  async function handleSendText(textToSend?: string, speakReply = false) {
    const msg = (textToSend ?? draft).trim();
    if (!msg || busy) return;
    setBusy(true);
    if (!textToSend) setDraft("");
    try {
      if (speakReply) {
        const res = await mayaApi.sendVoiceTextTurn({
          text: msg,
          conversation_id: activeConvId,
          language,
        });
        setActiveConvId(res.conversation_id);
        speakTextOrAudio(res.spoken_text, language, res.audio_base64, res.mime_type);
        const [cRes, mRes] = await Promise.all([
          mayaApi.listConversations(),
          mayaApi.getMessages(res.conversation_id),
        ]);
        setConversations(cRes.conversations);
        setMessages(mRes.messages);
      } else {
        const res = await mayaApi.sendChatTurn({
          message: msg,
          conversation_id: activeConvId,
          language,
        });
        setActiveConvId(res.conversation_id);
        const [cRes, mRes, aRes] = await Promise.all([
          mayaApi.listConversations(),
          mayaApi.getMessages(res.conversation_id),
          mayaApi.listApprovals(),
        ]);
        setConversations(cRes.conversations);
        setMessages(mRes.messages);
        setApprovals(aRes.approvals);
      }
    } finally {
      setBusy(false);
    }
  }

  function handlePushToTalk() {
    if (listening) return;
    setVoiceNote(null);
    if (!supportsBrowserSpeechRecognition()) {
      setVoiceNote("Browser SpeechRecognition unavailable in this browser; please type your message.");
      return;
    }
    setListening(true);
    recognizeOnceViaBrowser(
      language,
      (transcript) => {
        setListening(false);
        void handleSendText(transcript, true);
      },
      (err) => {
        setListening(false);
        setVoiceNote(err);
      }
    );
  }

  if (!authed) {
    return (
      <div className="login-shell">
        <form className="card" style={{ width: "360px", display: "grid", gap: "0.75rem" }} onSubmit={handleLogin}>
          <h2 style={{ margin: 0 }}>MAYA Assistant</h2>
          <p style={{ margin: 0, color: "var(--muted)", fontSize: "0.875rem" }}>
            Private single-owner cloud workspace
          </p>
          <input className="input" value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Username" />
          <input
            className="input"
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Owner password"
          />
          {authError && <div style={{ color: "var(--danger)", fontSize: "0.85rem" }}>{authError}</div>}
          <button className="btn primary" type="submit">Sign In</button>
        </form>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <strong>MAYA Cloud</strong>
          <span className="badge">{language.toUpperCase()}</span>
        </div>

        <div className="nav-tabs">
          {(["chat", "memory", "tasks", "approvals", "devices", "settings"] as Tab[]).map((t) => (
            <button key={t} className={`btn ${tab === t ? "active" : ""}`} onClick={() => setTab(t)}>
              {t.charAt(0).toUpperCase() + t.slice(1)}
              {t === "approvals" && approvals.filter((a) => a.status === "pending").length > 0
                ? ` (${approvals.filter((a) => a.status === "pending").length})`
                : ""}
            </button>
          ))}
        </div>

        <button
          className="btn primary"
          onClick={async () => {
            const c = await mayaApi.createConversation("New Conversation", language);
            setConversations([c, ...conversations]);
            setActiveConvId(c.id);
            setMessages([]);
            setTab("chat");
          }}
        >
          + New Conversation
        </button>

        <div className="conv-list">
          {conversations.map((c) => (
            <div key={c.id} className="conv-row">
              <button
                className={`btn ${activeConvId === c.id ? "active" : ""}`}
                style={{ flex: 1, textAlign: "left", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                onClick={() => {
                  setActiveConvId(c.id);
                  setTab("chat");
                }}
              >
                {c.title}
              </button>
              <button
                className="btn"
                title="Delete conversation"
                onClick={async () => {
                  await mayaApi.deleteConversation(c.id);
                  setConversations(conversations.filter((x) => x.id !== c.id));
                  if (activeConvId === c.id) {
                    setActiveConvId(null);
                    setMessages([]);
                  }
                }}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div>
            <strong>{tab.toUpperCase()}</strong>
            {voiceNote && <span style={{ marginLeft: "0.75rem", color: "var(--warn)", fontSize: "0.8rem" }}>{voiceNote}</span>}
          </div>
          <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
            <select style={{ width: "auto" }} value={language} onChange={(e) => setLanguage(e.target.value as LanguageCode)}>
              <option value="en">English (en)</option>
              <option value="hi">Hindi (hi)</option>
              <option value="mr">Marathi (mr)</option>
            </select>
            <button className="btn" onClick={() => stopSpeaking()}>Stop Audio</button>
            <button
              className="btn"
              onClick={async () => {
                await mayaApi.logout().catch(() => {});
                clearTokens();
                setAuthed(false);
              }}
            >
              Logout
            </button>
          </div>
        </header>

        {tab === "chat" && (
          <>
            <div className="content messages">
              {messages.length === 0 && (
                <div className="card" style={{ color: "var(--muted)" }}>
                  Start a conversation with MAYA via text or click Speak to activate your microphone.
                </div>
              )}
              {messages.map((m) => (
                <div key={m.id} className={`msg ${m.role}`}>
                  <div>{m.content}</div>
                  <div className="msg-meta">
                    {m.role} {m.provider ? `· ${m.provider}` : ""} · {new Date(m.created_at).toLocaleTimeString()}
                  </div>
                </div>
              ))}
            </div>
            <div className="composer">
              <input
                className="input"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void handleSendText()}
                placeholder="Ask MAYA anything..."
              />
              <button className="btn primary" disabled={busy} onClick={() => void handleSendText()}>
                {busy ? "..." : "Send"}
              </button>
              <button className="btn" disabled={listening || busy} onClick={handlePushToTalk}>
                {listening ? "Listening..." : "Speak"}
              </button>
            </div>
          </>
        )}

        {tab === "memory" && (
          <div className="content" style={{ display: "grid", gap: "0.75rem", alignContent: "start" }}>
            <div className="card" style={{ display: "flex", gap: "0.5rem" }}>
              <input className="input" value={memInput} onChange={(e) => setMemInput(e.target.value)} placeholder="Add preference or fact..." />
              <select style={{ width: "150px" }} value={memCategory} onChange={(e) => setMemCategory(e.target.value)}>
                <option value="fact">Fact</option>
                <option value="preference">Preference</option>
              </select>
              <button
                className="btn primary"
                onClick={async () => {
                  if (!memInput.trim()) return;
                  const created = await mayaApi.createMemory({ content: memInput, category: memCategory, privacy_level: "private" });
                  setMemories([created, ...memories]);
                  setMemInput("");
                }}
              >
                Save
              </button>
            </div>
            {memories.map((m) => (
              <div key={m.id} className="card" style={{ display: "flex", justifyContent: "space-between", gap: "0.75rem" }}>
                <div>
                  <div>{m.content}</div>
                  <div className="msg-meta">
                    {m.category} · {m.provenance} · conf={m.confidence.toFixed(2)} · {m.user_approved ? "Approved" : "Pending approval"}
                  </div>
                </div>
                <div style={{ display: "flex", gap: "0.4rem" }}>
                  {!m.user_approved && (
                    <button
                      className="btn primary"
                      onClick={async () => {
                        const upd = await mayaApi.updateMemory(m.id, { user_approved: true });
                        setMemories(memories.map((x) => (x.id === m.id ? upd : x)));
                      }}
                    >
                      Approve
                    </button>
                  )}
                  <button
                    className="btn danger"
                    onClick={async () => {
                      await mayaApi.deleteMemory(m.id);
                      setMemories(memories.filter((x) => x.id !== m.id));
                    }}
                  >
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

        {tab === "tasks" && (
          <div className="content" style={{ display: "grid", gap: "0.75rem", alignContent: "start" }}>
            <div className="card" style={{ display: "flex", gap: "0.5rem" }}>
              <input className="input" value={taskTitle} onChange={(e) => setTaskTitle(e.target.value)} placeholder="Background reminder/task title..." />
              <button
                className="btn primary"
                onClick={async () => {
                  if (!taskTitle.trim()) return;
                  await mayaApi.createTask({ job_type: "reminder_ping", title: taskTitle, risk_level: 0 });
                  setTaskTitle("");
                  setTasks((await mayaApi.listTasks()).tasks);
                }}
              >
                Enqueue
              </button>
              <button
                className="btn"
                onClick={async () => {
                  await mayaApi.processNextTask();
                  setTasks((await mayaApi.listTasks()).tasks);
                }}
              >
                Run Next Due
              </button>
            </div>
            {tasks.map((t) => (
              <div key={t.id} className="card" style={{ display: "flex", justifyContent: "space-between" }}>
                <div>
                  <strong>{t.title}</strong> <span className="badge">{t.status}</span>
                  <div className="msg-meta">Type: {t.job_type} · Risk L{t.risk_level} · Attempts: {t.attempts}/{t.max_attempts}</div>
                </div>
                {t.status === "pending" && (
                  <button
                    className="btn danger"
                    onClick={async () => {
                      await mayaApi.cancelTask(t.id);
                      setTasks((await mayaApi.listTasks()).tasks);
                    }}
                  >
                    Cancel
                  </button>
                )}
              </div>
            ))}
          </div>
        )}

        {tab === "approvals" && (
          <div className="content" style={{ display: "grid", gap: "0.75rem", alignContent: "start" }}>
            {approvals.length === 0 && <div className="card">No approval requests.</div>}
            {approvals.map((a) => (
              <div key={a.id} className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div>
                  <strong>{a.summary}</strong> <span className="badge">{a.status}</span>
                  <div className="msg-meta">Action: {a.action_name} · Risk Level {a.risk_level}</div>
                </div>
                {a.status === "pending" && (
                  <div style={{ display: "flex", gap: "0.4rem" }}>
                    <button
                      className="btn primary"
                      onClick={async () => {
                        const phrase = a.strong_confirmation_required ? window.prompt("Type CONFIRM for Level 3 action:") || "" : undefined;
                        await mayaApi.decideApproval(a.id, true, phrase);
                        setApprovals((await mayaApi.listApprovals()).approvals);
                      }}
                    >
                      Approve
                    </button>
                    <button
                      className="btn danger"
                      onClick={async () => {
                        await mayaApi.decideApproval(a.id, false);
                        setApprovals((await mayaApi.listApprovals()).approvals);
                      }}
                    >
                      Reject
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}

        {tab === "devices" && (
          <div className="content" style={{ display: "grid", gap: "0.75rem", alignContent: "start" }}>
            <div className="card" style={{ display: "flex", gap: "0.5rem" }}>
              <input className="input" value={newDeviceName} onChange={(e) => setNewDeviceName(e.target.value)} placeholder="Laptop companion name..." />
              <button
                className="btn primary"
                onClick={async () => {
                  if (!newDeviceName.trim()) return;
                  const d = await mayaApi.enrollDevice(newDeviceName, "windows_companion");
                  setEnrolledToken(d.device_token);
                  setNewDeviceName("");
                  setDevices((await mayaApi.listDevices()).devices);
                }}
              >
                Enroll Companion
              </button>
            </div>
            {enrolledToken && (
              <div className="card" style={{ borderColor: "var(--warn)" }}>
                One-time device token (copy now): <code>{enrolledToken}</code>
              </div>
            )}
            {devices.map((d) => (
              <div key={d.id} className="card" style={{ display: "flex", justifyContent: "space-between" }}>
                <div>
                  <strong>{d.name}</strong> <span className="badge">{d.device_type}</span>{" "}
                  <span className="badge">{d.is_revoked ? "REVOKED" : "ACTIVE"}</span>
                </div>
                {!d.is_revoked && (
                  <button
                    className="btn danger"
                    onClick={async () => {
                      await mayaApi.revokeDevice(d.id);
                      setDevices((await mayaApi.listDevices()).devices);
                    }}
                  >
                    Revoke
                  </button>
                )}
              </div>
            ))}
          </div>
        )}

        {tab === "settings" && (
          <div className="content" style={{ display: "grid", gap: "0.75rem", alignContent: "start" }}>
            <div className="card">
              <h3 style={{ marginTop: 0 }}>LLM Providers</h3>
              {providers.map((p) => (
                <div key={p.provider} style={{ display: "flex", justifyContent: "space-between", padding: "0.25rem 0" }}>
                  <span>{p.provider} ({p.model})</span>
                  <span className="badge">{p.available ? (p.healthy ? "Healthy" : "Degraded") : "Not Configured"}</span>
                </div>
              ))}
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <h3 style={{ margin: 0 }}>Recent Audit Log</h3>
                <button className="btn" onClick={async () => setAuditEvents((await mayaApi.getAudit()).events)}>Refresh Audit</button>
              </div>
              <pre style={{ fontSize: "0.78rem", overflowX: "auto" }}>
                {JSON.stringify(auditEvents.slice(0, 10), null, 2)}
              </pre>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
export default App;
