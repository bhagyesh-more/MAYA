const API_BASE = "/api/v1";
const ACCESS_KEY = "maya_access_token";
const REFRESH_KEY = "maya_refresh_token";

export function getAccessToken(): string | null {
  return localStorage.getItem(ACCESS_KEY);
}

export function setTokens(access: string, refresh: string): void {
  localStorage.setItem(ACCESS_KEY, access);
  localStorage.setItem(REFRESH_KEY, refresh);
}

export function clearTokens(): void {
  localStorage.removeItem(ACCESS_KEY);
  localStorage.removeItem(REFRESH_KEY);
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getAccessToken();
  const headers = new Headers(init.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (resp.status === 401) {
    const refresh = localStorage.getItem(REFRESH_KEY);
    if (refresh && path !== "/auth/refresh" && path !== "/auth/login") {
      const rResp = await fetch(`${API_BASE}/auth/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: refresh }),
      });
      if (rResp.ok) {
        const data = await rResp.json();
        setTokens(data.access_token, data.refresh_token);
        headers.set("Authorization", `Bearer ${data.access_token}`);
        const retry = await fetch(`${API_BASE}${path}`, { ...init, headers });
        if (!retry.ok) throw new Error(await retry.text());
        return retry.json() as Promise<T>;
      }
    }
    clearTokens();
  }
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
  return resp.json() as Promise<T>;
}

export const mayaApi = {
  login: (username: string, password: string) =>
    apiFetch<{ access_token: string; refresh_token: string }>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  logout: () => apiFetch<{ logged_out: boolean }>("/auth/logout", { method: "POST" }),
  me: () => apiFetch<{ owner_id: string; username: string; role: string }>("/auth/me"),

  listConversations: () => apiFetch<{ conversations: import("./types").ConversationItem[] }>("/conversations"),
  createConversation: (title: string, language: string) =>
    apiFetch<import("./types").ConversationItem>("/conversations", {
      method: "POST",
      body: JSON.stringify({ title, language }),
    }),
  getMessages: (conversationId: string) =>
    apiFetch<{ conversation: import("./types").ConversationItem; messages: import("./types").ChatMessageItem[] }>(
      `/conversations/${conversationId}/messages`
    ),
  summarizeConversation: (conversationId: string) =>
    apiFetch<{ summary: string }>(`/conversations/${conversationId}/summarize`, { method: "POST" }),
  deleteConversation: (conversationId: string) =>
    apiFetch<{ deleted: boolean }>(`/conversations/${conversationId}`, { method: "DELETE" }),

  sendChatTurn: (payload: {
    message: string;
    conversation_id?: string | null;
    language: string;
    voice_mode?: boolean;
  }) =>
    apiFetch<{
      conversation_id: string;
      response_text: string;
      spoken_text: string;
      route: string;
      provider: string;
      pending_approvals: Array<{ id: string; action_name: string; summary: string }>;
    }>("/chat/turn", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  sendVoiceTextTurn: (payload: { text: string; conversation_id?: string | null; language: string }) =>
    apiFetch<{
      conversation_id: string;
      response_text: string;
      spoken_text: string;
      use_browser_speech: boolean;
      audio_base64: string | null;
      mime_type: string;
      tts_provider: string;
      should_stop_audio: boolean;
    }>("/voice/text-turn", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  sendVoiceAudioTurn: (audioBlob: Blob, conversationId: string | null, language: string) => {
    const form = new FormData();
    form.append("audio", audioBlob, "mic.webm");
    form.append("language", language);
    if (conversationId) form.append("conversation_id", conversationId);
    return apiFetch<{
      success: boolean;
      transcript?: string;
      conversation_id?: string;
      response_text?: string;
      spoken_text?: string;
      use_browser_speech?: boolean;
      audio_base64?: string | null;
      mime_type?: string;
      error?: string;
    }>("/voice/turn", { method: "POST", body: form });
  },

  listMemories: () => apiFetch<{ memories: import("./types").MemoryEntry[] }>("/memory"),
  searchMemories: (q: string) =>
    apiFetch<{ memories: import("./types").MemoryEntry[] }>(`/memory/search?q=${encodeURIComponent(q)}`),
  createMemory: (payload: { content: string; category: string; privacy_level: string }) =>
    apiFetch<import("./types").MemoryEntry>("/memory", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateMemory: (id: string, payload: Partial<import("./types").MemoryEntry>) =>
    apiFetch<import("./types").MemoryEntry>(`/memory/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteMemory: (id: string) => apiFetch<{ deleted: boolean }>(`/memory/${id}`, { method: "DELETE" }),

  listTasks: () => apiFetch<{ tasks: import("./types").TaskItem[] }>("/tasks"),
  createTask: (payload: { job_type: string; title: string; risk_level: number }) =>
    apiFetch<{ task: import("./types").TaskItem }>("/tasks", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  processNextTask: () => apiFetch<{ processed: boolean; task: import("./types").TaskItem | null }>("/tasks/process-next", { method: "POST" }),
  cancelTask: (id: string) => apiFetch<{ task: import("./types").TaskItem }>(`/tasks/${id}/cancel`, { method: "POST" }),

  listApprovals: () => apiFetch<{ approvals: import("./types").ApprovalItem[] }>("/approvals"),
  decideApproval: (id: string, approved: boolean, phrase?: string) =>
    apiFetch<{ approval: import("./types").ApprovalItem }>(`/approvals/${id}/decide`, {
      method: "POST",
      body: JSON.stringify({ approved, strong_confirmation_phrase: phrase }),
    }),

  listDevices: () => apiFetch<{ devices: import("./types").DeviceItem[] }>("/devices"),
  enrollDevice: (name: string, device_type: string) =>
    apiFetch<{ device_id: string; name: string; device_type: string; device_token: string }>("/devices/enroll", {
      method: "POST",
      body: JSON.stringify({ name, device_type }),
    }),
  revokeDevice: (id: string) => apiFetch<{ is_revoked: boolean }>(`/devices/${id}/revoke`, { method: "POST" }),

  getProviders: () =>
    apiFetch<{ llm: import("./types").ProviderHealthItem[]; stt: string[]; tts: Array<Record<string, unknown>> }>("/providers"),
  getAudit: () => apiFetch<{ events: Array<Record<string, unknown>> }>("/audit?limit=30"),
};
