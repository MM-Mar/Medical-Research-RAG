import React, { useEffect, useState } from "react";

import { getToken, setToken } from "./api";
import { AdminPage } from "./pages/AdminPage";
import { ChatPage } from "./pages/ChatPage";
import { LoginPage } from "./pages/LoginPage";

type View = "chat" | "admin";

export function App() {
  const [authed, setAuthed] = useState<boolean>(() => Boolean(getToken()));
  const [view, setView] = useState<View>("chat");

  useEffect(() => {
    if (!authed) setView("chat");
  }, [authed]);

  if (!authed) {
    return <LoginPage onSuccess={() => setAuthed(true)} />;
  }

  return (
    <div className="app">
      <header className="topbar">
        <span className="brand">Medical-Research-RAG</span>
        <nav>
          <button className={view === "chat" ? "active" : ""} onClick={() => setView("chat")}>
            对话
          </button>
          <button className={view === "admin" ? "active" : ""} onClick={() => setView("admin")}>
            管理后台
          </button>
          <button
            onClick={() => {
              setToken(null);
              setAuthed(false);
            }}
          >
            退出
          </button>
        </nav>
      </header>
      {view === "chat" ? <ChatPage /> : <AdminPage onBack={() => setView("chat")} />}
    </div>
  );
}
