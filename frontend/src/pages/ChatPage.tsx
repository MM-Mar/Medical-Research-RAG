import React, { useEffect, useRef, useState } from "react";

import { api, streamSSE } from "../api";
import type { ChatMessage, Citation, Conversation } from "../types";

const SUGGESTED = [
  "帕金森病的主要症状有哪些？",
  "左旋多巴治疗帕金森的作用机制",
  "LRRK2 基因突变与帕金森的关系",
  "阿尔茨海默病和帕金森病有什么区别？",
  "癫痫的主要发作类型有哪些？",
];

export function ChatPage() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [useAgent, setUseAgent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const loadConversations = async () => {
    try {
      const list = await api.get<Conversation[]>("/conversations");
      setConversations(list);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    loadConversations();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const openConversation = async (id: string) => {
    setCurrentId(id);
    setError(null);
    try {
      const rows = await api.get<Array<{ role: string; content: string; citations?: Citation[] }>>(
        `/conversations/${id}/messages`
      );
      setMessages(
        rows.map((r, i) => ({
          id: `${id}-${i}`,
          role: r.role === "user" ? "user" : "assistant",
          content: r.content,
          citations: r.citations || [],
        }))
      );
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const newConversation = () => {
    setCurrentId(null);
    setMessages([]);
    setError(null);
  };

  const deleteConversation = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await api.del(`/conversations/${id}`);
      setConversations((prev) => prev.filter((c) => c.session_id !== id));
      if (currentId === id) newConversation();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const send = async (text?: string) => {
    const question = (text ?? input).trim();
    if (!question || sending) return;
    setInput("");
    setError(null);
    setSending(true);

    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", content: question };
    const assistantId = `a-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      streaming: true,
    };
    setMessages((prev) => [...prev, userMsg, assistantMsg]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamSSE(
        "/chat/stream",
        { query: question, thread_id: currentId || undefined, use_agent: useAgent },
        (event, raw) => {
          if (event === "token") {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, content: m.content + raw } : m))
            );
          } else if (event === "final") {
            try {
              const payload = JSON.parse(raw);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        content: payload.answer || m.content,
                        citations: payload.citations || [],
                        guardDecision: payload.guard_decision,
                        guardMessage: payload.guard_message,
                        streaming: false,
                      }
                    : m
                )
              );
              if (payload.thread_id && !currentId) {
                setCurrentId(payload.thread_id);
              }
            } catch {
              setMessages((prev) =>
                prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m))
              );
            }
          } else if (event === "error") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, streaming: false, error: raw } : m
              )
            );
          }
        },
        controller.signal
      );
      loadConversations();
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        setError((e as Error).message);
      }
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m))
      );
    } finally {
      setSending(false);
      abortRef.current = null;
    }
  };

  const stop = () => {
    abortRef.current?.abort();
    setSending(false);
  };

  return (
    <div className="chat-layout">
      <aside className="sidebar">
        <div className="sidebar-head">
          <strong>会话</strong>
          <button onClick={newConversation}>＋ 新对话</button>
        </div>
        <div className="session-list">
          {conversations.map((c) => (
            <div
              key={c.session_id}
              className={`session-item ${currentId === c.session_id ? "active" : ""}`}
              onClick={() => openConversation(c.session_id)}
            >
              <span className="session-title">{c.title || "新会话"}</span>
              <button className="session-del" onClick={(e) => deleteConversation(c.session_id, e)}>
                ×
              </button>
            </div>
          ))}
          {conversations.length === 0 && <div className="muted small">暂无会话</div>}
        </div>
        <div className="sidebar-foot">
          <label className="toggle">
            <input type="checkbox" checked={useAgent} onChange={(e) => setUseAgent(e.target.checked)} />
            多 Agent 模式
          </label>
        </div>
      </aside>

      <main className="chat-main">
        <div className="messages">
          {messages.length === 0 && (
            <div className="welcome">
              <h2>医学研究 RAG 助手</h2>
              <p className="muted">基于神经退行性疾病知识库的检索增强问答</p>
              <div className="suggestions">
                {SUGGESTED.map((q) => (
                  <button key={q} onClick={() => send(q)}>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m) => (
            <div key={m.id} className={`msg ${m.role}`}>
              <div className="msg-role">{m.role === "user" ? "我" : "助手"}</div>
              <div className="msg-body">
                <div className="msg-content">{m.content || (m.streaming ? "…" : "")}</div>
                {m.guardDecision && m.guardDecision !== "pass" && (
                  <div className="guard-tag">Guard: {m.guardDecision}</div>
                )}
                {m.citations && m.citations.length > 0 && (
                  <div className="citations">
                    {m.citations.map((c, i) => (
                      <span key={i} className="citation-chip" title={c.source_id || ""}>
                        [{c.citation_index ?? c.index ?? i + 1}] {c.source_display || c.source_type}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        {error && <div className="error bar">{error}</div>}

        <div className="composer">
          <textarea
            value={input}
            placeholder="输入医学问题…"
            rows={2}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
          />
          {sending ? (
            <button onClick={stop} className="danger">
              停止
            </button>
          ) : (
            <button onClick={() => send()} disabled={!input.trim()}>
              发送
            </button>
          )}
        </div>
      </main>
    </div>
  );
}
