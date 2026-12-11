export type LanguageCode = "en" | "hi" | "mr";

export interface ConversationItem {
  id: string;
  title: string;
  language: string;
  summary: string | null;
  updated_at: string;
  created_at: string;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant" | "system" | "tool";
  content: string;
  language: string;
  provider?: string | null;
  model?: string | null;
  trace_id?: string | null;
  created_at: string;
}

export interface MemoryEntry {
  id: string;
  category: string;
  content: string;
  provenance: string;
  confidence: number;
  privacy_level: string;
  user_approved: boolean;
  retention_expires_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface TaskItem {
  id: string;
  job_type: string;
  title: string;
  status: string;
  risk_level: number;
  attempts: number;
  max_attempts: number;
  error_message: string | null;
  result: Record<string, unknown> | null;
  created_at: string;
}

export interface ApprovalItem {
  id: string;
  job_id: string | null;
  action_name: string;
  risk_level: number;
  target_resource: string | null;
  summary: string;
  status: string;
  strong_confirmation_required: boolean;
  created_at: string;
}

export interface DeviceItem {
  id: string;
  name: string;
  device_type: string;
  capabilities: string[];
  is_revoked: boolean;
  last_seen_at: string | null;
  created_at: string;
}

export interface ProviderHealthItem {
  provider: string;
  model: string;
  available: boolean;
  healthy: boolean;
  consecutive_failures: number;
  avg_latency_ms: number;
  last_error: string | null;
}
