export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  guardDecision?: string;
  guardMessage?: string | null;
  streaming?: boolean;
  error?: string;
}

export interface Citation {
  citation_index?: number;
  index?: number;
  source_type?: string;
  source_id?: string;
  source_display?: string;
  pmids?: string[];
  graph_path?: string | null;
}

export interface Conversation {
  session_id: string;
  title?: string | null;
  user_id?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface ToolInfo {
  name: string;
  description: string;
  kind?: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  components: Record<string, string>;
}

export interface SSEEvent {
  event: string;
  data: string;
}
