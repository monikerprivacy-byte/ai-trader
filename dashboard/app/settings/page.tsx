"use client";

import { useEffect, useState, useCallback } from "react";
import Sidebar from "@/components/Sidebar";
import RiskProfileCard from "@/components/RiskProfileCard";
import { API_BASE, fetchJSON, postJSON, type RiskProfile } from "@/lib/api";
import { CheckCircle2, KeyRound, Play, Save, ShieldCheck } from "lucide-react";

type RiskLevel = "low" | "medium" | "high";
const riskColors: Record<string, string> = { low: "#4da6ff", medium: "#e8c300", high: "#00e87b" };

type DhanCredentials = {
  client_id: string;
  has_client_id: boolean;
  has_access_token: boolean;
  access_token_preview: string;
  access_token_updated_at: string | null;
  credentials_path: string;
  broker_reconnect?: {
    attempted: boolean;
    ok: boolean;
    error?: string;
  };
};

type DhanVerifyResponse = {
  ok: boolean;
  client_id_match?: boolean;
  profile?: {
    dhanClientId?: string;
    tokenValidity?: string;
    activeSegment?: string;
    ddpi?: string;
    dataPlan?: string;
  };
  error?: string;
};

type SystemHealth = {
  backend?: { ok: boolean; message: string };
  database?: { ok: boolean; message: string };
  models?: Record<string, { ok: boolean; path: string }>;
  dhan?: {
    credentials?: { ok: boolean; client_id: string; token_preview: string; token_updated_at: string | null };
    broker_connected?: boolean;
    instrument_cache?: { ok: boolean; fresh: boolean; path: string; bytes: number };
  };
  runtime?: { trade_mode: string; broker: string; scanner_enabled: boolean };
};

async function dhanRequest<T>(path: string, body?: object): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(payload.error || payload.validation?.error || `API ${path} -> ${res.status}`);
  return payload as T;
}

export default function SettingsPage() {
  const [profiles, setProfiles] = useState<Record<RiskLevel, RiskProfile> | null>(null);
  const [activeRisk, setActiveRisk] = useState<RiskLevel>("medium");
  const [runMsg, setRunMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [dhanCreds, setDhanCreds] = useState<DhanCredentials | null>(null);
  const [dhanClientId, setDhanClientId] = useState("");
  const [dhanAccessToken, setDhanAccessToken] = useState("");
  const [savingDhan, setSavingDhan] = useState(false);
  const [verifyingDhan, setVerifyingDhan] = useState(false);
  const [dhanMsg, setDhanMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [health, setHealth] = useState<SystemHealth | null>(null);

  useEffect(() => {
    const cachedClientId = window.localStorage.getItem("dhan_client_id") || "";
    if (cachedClientId) setDhanClientId(cachedClientId);
  }, []);

  const load = useCallback(async () => {
    const p = await fetchJSON<Record<RiskLevel, RiskProfile>>("/api/risk/profiles").catch(() => null);
    if (p) setProfiles(p as Record<RiskLevel, RiskProfile>);
    const d = await fetchJSON<DhanCredentials>("/api/broker/dhan/credentials").catch(() => null);
    if (d) {
      setDhanCreds(d);
      setDhanClientId(d.client_id || "");
      if (d.client_id) window.localStorage.setItem("dhan_client_id", d.client_id);
    }
    const h = await fetchJSON<SystemHealth>("/api/system/health").catch(() => null);
    if (h) setHealth(h);
  }, []);

  useEffect(() => { load(); }, [load]);

  const runBacktest = async () => {
    setRunMsg(null);
    try {
      await postJSON("/api/backtest/run", { risk: activeRisk });
      setRunMsg({ type: "ok", text: `${activeRisk.toUpperCase()} BACKTEST STARTED` });
    } catch {
      setRunMsg({ type: "err", text: "FAILED TO START" });
    }
  };

  const saveDhanCredentials = async () => {
    if (!dhanClientId.trim()) {
      setDhanMsg({ type: "err", text: "CUSTOMER ID REQUIRED" });
      return;
    }
    setSavingDhan(true);
    setDhanMsg(null);
    try {
      const saved = await dhanRequest<DhanCredentials>("/api/broker/dhan/credentials", {
        client_id: dhanClientId.trim(),
        access_token: dhanAccessToken.trim() || undefined,
      });
      setDhanCreds(saved);
      setDhanClientId(saved.client_id || "");
      if (saved.client_id) window.localStorage.setItem("dhan_client_id", saved.client_id);
      setDhanAccessToken("");
      const reconnect = saved.broker_reconnect;
      setDhanMsg({
        type: reconnect?.attempted && !reconnect.ok ? "err" : "ok",
        text: reconnect?.attempted
          ? reconnect.ok
            ? "DHAN CREDENTIALS SAVED · BROKER CONNECTED"
            : `SAVED · BROKER RECONNECT FAILED${reconnect.error ? ` · ${reconnect.error}` : ""}`
          : "DHAN CREDENTIALS SAVED",
      });
      const h = await fetchJSON<SystemHealth>("/api/system/health").catch(() => null);
      if (h) setHealth(h);
    } catch (e: unknown) {
      setDhanMsg({ type: "err", text: e instanceof Error ? e.message.toUpperCase() : "SAVE FAILED" });
    } finally {
      setSavingDhan(false);
    }
  };

  const verifyDhanToken = async () => {
    setVerifyingDhan(true);
    setDhanMsg(null);
    try {
      const res = await dhanRequest<DhanVerifyResponse>("/api/broker/dhan/verify");
      if (res.ok) {
        const validity = res.profile?.tokenValidity ? ` · VALID ${res.profile.tokenValidity}` : "";
        const segment = res.profile?.activeSegment ? ` · ${res.profile.activeSegment}` : "";
        setDhanMsg({ type: "ok", text: `DHAN PROFILE OK${validity}${segment}` });
        const h = await fetchJSON<SystemHealth>("/api/system/health").catch(() => null);
        if (h) setHealth(h);
      } else {
        setDhanMsg({ type: "err", text: (res.error || "DHAN VERIFY FAILED").toUpperCase() });
      }
    } catch (e: unknown) {
      setDhanMsg({ type: "err", text: e instanceof Error ? e.message.toUpperCase() : "VERIFY FAILED" });
    } finally {
      setVerifyingDhan(false);
    }
  };

  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <main className="flex-1 p-5 overflow-y-auto">
        <div className="mb-5">
          <h1 className="text-sm font-bold uppercase tracking-wider" style={{ color: '#00e87b' }}>Settings</h1>
          <p className="text-[10px] mt-0.5" style={{ color: '#3d4450' }}>RISK PROFILES, EXECUTION, SYSTEM CONFIG</p>
        </div>

        {/* Risk profile selection */}
        <div className="t-panel p-5 mb-4">
          <h2 className="text-[12px] font-bold uppercase tracking-wider mb-1" style={{ color: '#c8cdd5' }}>Risk Profile</h2>
          <p className="text-[10px] mb-4" style={{ color: '#5a6270' }}>
            Controls lot size, stop-loss, targets, max trades, and premium caps.
          </p>

          {profiles ? (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-[1px] mb-4">
              {(["low", "medium", "high"] as RiskLevel[]).map(r => (
                <RiskProfileCard
                  key={r}
                  level={r}
                  profile={profiles[r]}
                  active={activeRisk === r}
                  onSelect={setActiveRisk}
                />
              ))}
            </div>
          ) : (
            <div className="text-[11px]" style={{ color: '#3d4450' }}>LOADING...</div>
          )}

          <div className="flex items-center gap-3 mt-3">
            <button
              onClick={runBacktest}
              className="flex items-center gap-2 px-4 py-2 text-[10px] font-bold uppercase tracking-wider transition-all"
              style={{ background: riskColors[activeRisk], color: '#000' }}
            >
              <Play className="w-3 h-3" />
              RUN {activeRisk.toUpperCase()} BACKTEST
            </button>

            {runMsg && (
              <span className="text-[11px]" style={{ color: runMsg.type === "ok" ? '#00e87b' : '#ff3e3e' }}>
                {runMsg.text}
              </span>
            )}
          </div>
        </div>

        {/* Dhan API credentials */}
        <div className="t-panel p-5 mb-4">
          <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-3 mb-4">
            <div>
              <h2 className="flex items-center gap-2 text-[12px] font-bold uppercase tracking-wider mb-1" style={{ color: '#c8cdd5' }}>
                <KeyRound className="w-3.5 h-3.5" style={{ color: '#4da6ff' }} />
                Dhan API
              </h2>
              <p className="text-[10px]" style={{ color: '#5a6270' }}>
                Customer ID stays saved locally. Paste only a fresh access token when it changes.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <span className="t-badge" style={{
                borderColor: dhanCreds?.has_client_id ? '#1a5c3a' : '#3a3a1a',
                color: dhanCreds?.has_client_id ? '#00e87b' : '#e8c300',
                background: dhanCreds?.has_client_id ? '#0a2a18' : '#1a1a0a',
              }}>
                ID {dhanCreds?.has_client_id ? "SAVED" : "MISSING"}
              </span>
              <span className="t-badge" style={{
                borderColor: dhanCreds?.has_access_token ? '#1a5c3a' : '#3a3a1a',
                color: dhanCreds?.has_access_token ? '#00e87b' : '#e8c300',
                background: dhanCreds?.has_access_token ? '#0a2a18' : '#1a1a0a',
              }}>
                TOKEN {dhanCreds?.has_access_token ? dhanCreds.access_token_preview : "MISSING"}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-[minmax(220px,0.8fr)_minmax(260px,1.2fr)_auto] gap-3 items-end">
            <label className="block">
              <span className="block text-[9px] uppercase tracking-[1.5px] mb-1" style={{ color: '#5a6270' }}>
                Customer ID
              </span>
              <input
                value={dhanClientId}
                onChange={(e) => setDhanClientId(e.target.value)}
                placeholder="1110480081"
                className="w-full"
                autoComplete="off"
              />
            </label>

            <label className="block">
              <span className="block text-[9px] uppercase tracking-[1.5px] mb-1" style={{ color: '#5a6270' }}>
                Fresh Access Token
              </span>
              <input
                type="password"
                value={dhanAccessToken}
                onChange={(e) => setDhanAccessToken(e.target.value)}
                placeholder={dhanCreds?.has_access_token ? "Leave blank to keep saved token" : "Paste access token"}
                className="w-full"
                autoComplete="off"
              />
            </label>

            <div className="flex gap-2">
              <button
                onClick={saveDhanCredentials}
                disabled={savingDhan}
                className="t-btn t-btn-green flex items-center gap-1.5 px-3 py-[7px] text-[10px] font-bold uppercase tracking-wider disabled:opacity-50"
              >
                <Save className="w-3 h-3" />
                {savingDhan ? "SAVING" : "SAVE & CONNECT"}
              </button>
              <button
                onClick={verifyDhanToken}
                disabled={verifyingDhan || !dhanCreds?.has_access_token}
                className="t-btn flex items-center gap-1.5 px-3 py-[7px] text-[10px] font-bold uppercase tracking-wider disabled:opacity-50"
              >
                <ShieldCheck className="w-3 h-3" />
                {verifyingDhan ? "VERIFYING" : "VERIFY"}
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 mt-3">
            {dhanMsg && (
              <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase" style={{ color: dhanMsg.type === "ok" ? '#00e87b' : '#ff3e3e' }}>
                {dhanMsg.type === "ok" && <CheckCircle2 className="w-3 h-3" />}
                {dhanMsg.text}
              </span>
            )}
            {dhanCreds?.access_token_updated_at && (
              <span className="text-[10px]" style={{ color: '#3d4450' }}>
                TOKEN UPDATED {dhanCreds.access_token_updated_at}
              </span>
            )}
          </div>
        </div>

        {/* System info */}
        <div className="t-panel p-5 mb-4">
          <h2 className="text-[12px] font-bold uppercase tracking-wider mb-4" style={{ color: '#c8cdd5' }}>System Info</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-[11px]">
            {[
              { label: "Flask API",        value: "http://localhost:5050" },
              { label: "Next.js Frontend", value: "http://localhost:3000" },
              { label: "Database",         value: "PostgreSQL (local)" },
              { label: "Index Symbol",     value: "NIFTY-I (TrueData)" },
              { label: "Data Range",       value: "Sep 2025 – Mar 2026" },
              { label: "Option Format",    value: "NIFTY+YYMMDD+STRIKE+CE/PE" },
            ].map(({ label, value }) => (
              <div key={label} className="flex items-start gap-3">
                <span className="w-[5px] h-[5px] mt-1 flex-shrink-0" style={{ background: '#00e87b' }} />
                <div>
                  <p style={{ color: '#5a6270' }}>{label}</p>
                  <p className="font-semibold" style={{ color: '#c8cdd5' }}>{value}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Readiness health */}
        <div className="t-panel p-5 mb-4">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-[12px] font-bold uppercase tracking-wider" style={{ color: '#c8cdd5' }}>System Health</h2>
            <button onClick={load} className="t-btn text-[10px] px-3 py-1">REFRESH</button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-[1px]">
            {[
              { label: "Backend", ok: health?.backend?.ok, value: health?.backend?.message ?? "..." },
              { label: "Database", ok: health?.database?.ok, value: health?.database?.ok ? "PostgreSQL connected" : "PostgreSQL offline" },
              { label: "Broker", ok: health?.dhan?.broker_connected, value: `${health?.runtime?.broker ?? "..."} · ${health?.runtime?.trade_mode ?? ""}` },
              { label: "Dhan Cache", ok: health?.dhan?.instrument_cache?.ok && health?.dhan?.instrument_cache?.fresh, value: health?.dhan?.instrument_cache?.ok ? `${Math.round((health?.dhan?.instrument_cache?.bytes ?? 0) / 1024 / 1024)} MB` : "Missing" },
            ].map(item => (
              <div key={item.label} className="p-3" style={{ background: '#111318', border: '1px solid #1e222c' }}>
                <p className="text-[9px] uppercase tracking-[1.5px] mb-1" style={{ color: '#5a6270' }}>{item.label}</p>
                <div className="flex items-center gap-2">
                  <span className="w-[6px] h-[6px]" style={{ background: item.ok ? '#00e87b' : '#ff3e3e' }} />
                  <span className="text-[10px] font-semibold uppercase" style={{ color: item.ok ? '#00e87b' : '#ff3e3e' }}>
                    {item.ok ? "OK" : "BLOCKED"}
                  </span>
                </div>
                <p className="text-[10px] mt-1 truncate" style={{ color: '#c8cdd5' }}>{item.value}</p>
              </div>
            ))}
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-3">
            {Object.entries(health?.models ?? {}).map(([name, info]) => (
              <span key={name} className="t-badge" style={{
                borderColor: info.ok ? '#1a5c3a' : '#5c1a1a',
                color: info.ok ? '#00e87b' : '#ff3e3e',
                background: info.ok ? '#0a2a18' : '#2a0a0a',
              }}>
                {name.replace(/_/g, " ")} {info.ok ? "LOADED" : "MISSING"}
              </span>
            ))}
          </div>
        </div>

        {/* CLI reference */}
        <div className="t-panel p-5">
          <h2 className="text-[12px] font-bold uppercase tracking-wider mb-4" style={{ color: '#c8cdd5' }}>CLI Reference</h2>
          <div className="space-y-2">
            {[
              { cmd: "python scripts/tick_replay_backtest.py --risk high",      desc: "Full backtest HIGH" },
              { cmd: "python scripts/forward_test.py --risk medium",             desc: "OOS forward test" },
              { cmd: "python scripts/train_rl_exit.py --epochs 15",              desc: "Train tabular RL" },
              { cmd: "python scripts/train_dqn_exit.py --epochs 10",             desc: "Train DQN agent" },
              { cmd: "python scripts/paper_trade.py --replay 2026-03-20",        desc: "Replay paper trade" },
              { cmd: "python scripts/paper_trade.py",                            desc: "Live paper trading" },
              { cmd: "python frontend/app.py",                                   desc: "Flask API (5050)" },
              { cmd: "npm run dev",                                               desc: "Next.js dev (3000)" },
            ].map(({ cmd, desc }) => (
              <div key={cmd} className="flex items-start gap-3">
                <code className="text-[10px] px-2 py-1 flex-1" style={{ background: '#111318', border: '1px solid #1e222c', color: '#4da6ff' }}>
                  {cmd}
                </code>
                <span className="text-[10px] w-36 flex-shrink-0 pt-1" style={{ color: '#5a6270' }}>{desc}</span>
              </div>
            ))}
          </div>
        </div>
      </main>
    </div>
  );
}
