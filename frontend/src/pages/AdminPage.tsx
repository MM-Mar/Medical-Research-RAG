import React, { useEffect, useState } from "react";

import { api } from "../api";
import type { HealthResponse, ToolInfo } from "../types";

interface Props {
  onBack: () => void;
}

type Tab = "health" | "tools" | "terms" | "traces" | "files" | "eval";

export function AdminPage({ onBack }: Props) {
  const [tab, setTab] = useState<Tab>("health");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [tools, setTools] = useState<ToolInfo[]>([]);
  const [terms, setTerms] = useState<{ total: number; terms: Array<Record<string, string>> } | null>(null);
  const [traces, setTraces] = useState<{ traces: Array<Record<string, unknown>>; total: number } | null>(null);
  const [files, setFiles] = useState<{ total: number; files: Array<{ name: string; size: number }> } | null>(null);
  const [evalResult, setEvalResult] = useState<unknown>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setError(null);
    const run = async () => {
      setLoading(true);
      try {
        if (tab === "health") setHealth(await api.get<HealthResponse>("/health"));
        else if (tab === "tools") setTools(await api.get<ToolInfo[]>("/tools"));
        else if (tab === "terms") setTerms(await api.get("/admin/query-terms"));
        else if (tab === "traces") setTraces(await api.get("/admin/traces"));
        else if (tab === "files") setFiles(await api.get("/admin/file-storage"));
        else if (tab === "eval") setEvalResult(await api.get("/eval/results"));
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setLoading(false);
      }
    };
    run();
  }, [tab]);

  return (
    <div className="admin-layout">
      <aside className="sidebar">
        <div className="sidebar-head">
          <strong>管理后台</strong>
          <button onClick={onBack}>返回对话</button>
        </div>
        <div className="session-list">
          {(
            [
              ["health", "系统健康"],
              ["tools", "Agent 工具"],
              ["terms", "术语归一化表"],
              ["traces", "执行轨迹"],
              ["files", "文档库"],
              ["eval", "评测结果"],
            ] as Array<[Tab, string]>
          ).map(([key, label]) => (
            <div
              key={key}
              className={`session-item ${tab === key ? "active" : ""}`}
              onClick={() => setTab(key)}
            >
              <span className="session-title">{label}</span>
            </div>
          ))}
        </div>
      </aside>

      <main className="admin-main">
        {error && <div className="error bar">{error}</div>}
        {loading && <div className="muted">加载中…</div>}

        {tab === "health" && health && (
          <div>
            <h2>系统健康</h2>
            <p>状态：{health.status} · 版本：{health.version}</p>
            <table className="table">
              <tbody>
                {Object.entries(health.components).map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>{v}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "tools" && (
          <div>
            <h2>Agent 工具（{tools.length}）</h2>
            {tools.map((t) => (
              <div key={t.name} className="card">
                <strong>{t.name}</strong>
                <p className="muted small">{t.description}</p>
              </div>
            ))}
          </div>
        )}

        {tab === "terms" && terms && (
          <div>
            <h2>术语归一化表（{terms.total} 条）</h2>
            <table className="table">
              <thead>
                <tr>
                  <th>别名</th>
                  <th>标准名</th>
                  <th>类型</th>
                </tr>
              </thead>
              <tbody>
                {terms.terms.slice(0, 200).map((t, i) => (
                  <tr key={i}>
                    <td>{t.alias}</td>
                    <td>{t.standard}</td>
                    <td>{t.entity_type}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "traces" && traces && (
          <div>
            <h2>执行轨迹（{traces.total}）</h2>
            {traces.total === 0 && <p className="muted">暂无轨迹，发起一次对话后可见。</p>}
            {traces.traces.map((t, i) => (
              <div key={i} className="card">
                <div>
                  <strong>{String(t.run_id || "").slice(0, 12)}</strong> · thread={String(t.thread_id || "-")}
                </div>
                <div className="muted small">path: {JSON.stringify(t.path)}</div>
              </div>
            ))}
          </div>
        )}

        {tab === "files" && files && (
          <div>
            <h2>文档库（{files.total} 篇）</h2>
            <table className="table">
              <tbody>
                {files.files.map((f) => (
                  <tr key={f.name}>
                    <td>{f.name}</td>
                    <td>{f.size} B</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "eval" && (
          <div>
            <h2>评测结果</h2>
            <pre className="pre">{JSON.stringify(evalResult, null, 2)}</pre>
          </div>
        )}
      </main>
    </div>
  );
}
