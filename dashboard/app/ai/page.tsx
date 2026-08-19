"use client";

import { useEffect, useState, useCallback } from "react";
import Sidebar from "@/components/Sidebar";
import { fetchJSON } from "@/lib/api";
import { RefreshCw, CheckCircle2, XCircle, Clock, Activity } from "lucide-react";

type FileInfo = {
  exists?: boolean;
  loaded?: boolean;
  path?: string;
  bytes?: number;
  updated_at?: string | null;
  [key: string]: any;
};

type AIStatus = {
  macro?: FileInfo & { metrics?: Record<string, number>; features?: number; algorithm?: string | null };
  micro?: FileInfo;
  decision_filter?: FileInfo;
  strategy_models?: { count: number; files: string[]; path: string };
  rl?: FileInfo;
  dqn?: FileInfo;
  vol_surface?: FileInfo;
  kelly?: { enabled: boolean; initial_capital: number; lot_size: number; rolling_window: number; max_lots: number; mode: string };
  provider?: { name?: string; live_quotes?: boolean; historical_source?: string };
  training_blockers?: Record<string, string>;
  data?: Record<string, number>;
};

const money = (v?: number) => `₹${Number(v ?? 0).toLocaleString("en-IN")}`;
const pct = (v?: number) => typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "--";
const dateText = (v?: string | null) => v ? new Date(v).toLocaleString("en-IN") : "--";

function StatusDot({ ok }: { ok?: boolean }) {
  return ok
    ? <CheckCircle2 className="w-4 h-4" style={{ color: '#00e87b' }} />
    : <XCircle className="w-4 h-4" style={{ color: '#ff3e3e' }} />;
}

function ModelCard({
  title,
  color,
  file,
  ok,
  command,
  rows,
  note,
}: {
  title: string;
  color: string;
  file: string;
  ok?: boolean;
  command?: string;
  rows: Array<[string, string | number | null | undefined]>;
  note?: string;
}) {
  return (
    <div className="t-panel p-5">
      <div className="flex items-start justify-between mb-4">
        <div>
          <h3 className="text-[12px] font-bold uppercase tracking-wider" style={{ color }}>{title}</h3>
          <p className="text-[10px] mt-0.5" style={{ color: '#3d4450' }}>{file}</p>
        </div>
        <StatusDot ok={ok} />
      </div>
      <div className="grid grid-cols-2 gap-x-6 gap-y-2 text-[11px]">
        {rows.map(([k, v]) => (
          <div key={k}>
            <span style={{ color: '#5a6270' }}>{k}</span>
            <p className="font-semibold" style={{ color: '#c8cdd5' }}>{v ?? "--"}</p>
          </div>
        ))}
      </div>
      {!ok && command && (
        <p className="text-[11px] mt-4 pt-4" style={{ color: '#3d4450', borderTop: '1px solid #252a33' }}>
          NOT LOADED — <code style={{ color: '#4da6ff' }}>{command}</code>
        </p>
      )}
      {note && (
        <p className="text-[10px] mt-3" style={{ color: '#5a6270' }}>{note}</p>
      )}
    </div>
  );
}

export default function AIPage() {
  const [status, setStatus] = useState<AIStatus>({});
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchJSON<AIStatus>("/api/ai/status").catch(() => ({}));
      setStatus(data);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  // Auto-refresh every 30s
  useEffect(() => {
    const id = setInterval(load, 30_000);
    return () => clearInterval(id);
  }, [load]);

  const macro = status.macro ?? {};
  const data = status.data ?? {};
  const strategyCount = status.strategy_models?.count ?? 0;
  const blockers = status.training_blockers ?? {};

  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <main className="flex-1 p-5 overflow-y-auto">
        <div className="flex items-center justify-between mb-5">
          <div>
            <h1 className="text-sm font-bold uppercase tracking-wider" style={{ color: '#00e87b' }}>AI Models</h1>
            <p className="text-[10px] mt-0.5" style={{ color: '#3d4450' }}>REAL MODEL FILES, DATA READINESS & TRAINING STATUS</p>
          </div>
          <button onClick={load} disabled={loading} className="t-btn flex items-center gap-1.5 disabled:opacity-50">
            <RefreshCw className={`w-3 h-3 ${loading ? "animate-spin" : ""}`} /> REFRESH
          </button>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-6 gap-[1px] mb-4">
          {[
            ["Provider", status.provider?.name ?? "Dhan"],
            ["1m Candles", data.minute_candles ?? 0],
            ["Ticks", data.tick_data ?? 0],
            ["Decisions", data.decisions ?? 0],
            ["Snapshots", data.snapshots ?? 0],
            ["Journeys", data.journey_points ?? 0],
          ].map(([label, value]) => (
            <div key={String(label)} className="t-panel p-3">
              <p className="text-[9px] uppercase tracking-[1.5px]" style={{ color: '#5a6270' }}>{label}</p>
              <p className="text-lg font-bold" style={{ color: typeof value === "string" || Number(value) > 0 ? '#c8cdd5' : '#ff3e3e' }}>
                {typeof value === "string" ? value : Number(value).toLocaleString("en-IN")}
              </p>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-[1px] mb-4">
          <ModelCard
            title="Tabular Q-Learning"
            color="#4da6ff"
            file={status.rl?.path ?? "models/saved/rl_exit_agent.pkl"}
            ok={Boolean(status.rl?.loaded)}
            command="python scripts/train_rl_exit.py --epochs 10"
            rows={[
              ["States", status.rl?.states?.toLocaleString?.() ?? 0],
              ["Episodes", status.rl?.episodes?.toLocaleString?.() ?? 0],
              ["Actions", "HOLD / EXIT / TIGHTEN"],
              ["Updated", dateText(status.rl?.updated_at)],
            ]}
            note={status.rl?.loaded ? "Loaded from local file. Current model is thin; retrain after more Dhan option journeys." : "Train only after enough completed option-premium journeys exist."}
          />
          <ModelCard
            title="DQN Agent"
            color="#b388ff"
            file={status.dqn?.path ?? "models/saved/dqn_exit_agent.pt"}
            ok={Boolean(status.dqn?.loaded)}
            command="python scripts/train_dqn_exit.py --epochs 10"
            rows={[
              ["Episodes", status.dqn?.episodes?.toLocaleString?.() ?? 0],
              ["Training Steps", status.dqn?.training_steps?.toLocaleString?.() ?? 0],
              ["Epsilon", status.dqn?.epsilon ?? "--"],
              ["Params", status.dqn?.params?.toLocaleString?.() ?? "--"],
            ]}
            note={status.dqn?.loaded ? "Loaded from local file. Replay buffer is still small; treat as experimental." : "Useful later; tabular is easier to audit with low data."}
          />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-[1px] mb-4">
          <ModelCard
            title="Macro ML Model"
            color="#4da6ff"
            file={macro.path ?? "models/saved/macro_model.pkl"}
            ok={Boolean(macro.exists)}
            rows={[
              ["Algorithm", macro.algorithm ?? "XGBoost"],
              ["Features", macro.features ?? 0],
              ["AUC", pct(macro.metrics?.auc_roc)],
              ["F1", pct(macro.metrics?.f1)],
              ["Recall", pct(macro.metrics?.recall)],
              ["Updated", dateText(macro.updated_at)],
            ]}
            note="Current trained file is actual local model metadata, not old dashboard assumptions."
          />
          <ModelCard
            title="Decision Filter"
            color="#00e87b"
            file={status.decision_filter?.path ?? "models/saved/decision_filter.pkl"}
            ok={Boolean(status.decision_filter?.exists)}
            command="python scripts/train_decision_filter.py --min-samples 30"
            rows={[
              ["Labels", data.decisions?.toLocaleString?.() ?? 0],
              ["Snapshots", data.snapshots?.toLocaleString?.() ?? 0],
              ["Mode", "Optional reranker"],
              ["Updated", dateText(status.decision_filter?.updated_at)],
            ]}
            note={blockers.decision_filter || "Needs mixed ACCEPT/AUTO_TEST and REJECT labels before training."}
          />
          <ModelCard
            title="Strategy Models"
            color="#e8c300"
            file={status.strategy_models?.path ?? "models/saved/strategy"}
            ok={strategyCount > 0}
            command="python scripts/train_outcome_models.py"
            rows={[
              ["Loaded Files", strategyCount],
              ["Data Source", "Outcome trades"],
              ["Current", strategyCount > 0 ? status.strategy_models?.files.join(", ") : "None"],
              ["Status", strategyCount > 0 ? "Ready" : "Blocked by labels"],
            ]}
            note={blockers.strategy_models || "No dummy models are shown as loaded."}
          />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-[1px]">
          <ModelCard
            title="Vol Surface"
            color="#00e87b"
            file={status.vol_surface?.path ?? "strategy/vol_surface.py"}
            ok={Boolean(status.vol_surface?.exists)}
            rows={[
              ["Type", "Strike scoring module"],
              ["Inputs", "IV / moneyness / OI / theta"],
              ["Live Source", "Dhan quote / depth / OI"],
              ["Updated", dateText(status.vol_surface?.updated_at)],
            ]}
            note={blockers.vol_surface || "Dhan live quotes are used when full chain snapshots are unavailable."}
          />
          <div className="t-panel p-5">
            <div className="flex items-center gap-2 mb-3">
              <Activity className="w-4 h-4" style={{ color: '#00e87b' }} />
              <h3 className="text-[12px] font-bold uppercase tracking-wider" style={{ color: '#00e87b' }}>Kelly Criterion Sizer</h3>
              <span className="text-[9px] px-2 py-0.5" style={{ color: '#e8c300', border: '1px solid #3a3210', background: '#1a1a0a' }}>PLANNED</span>
            </div>
            <p className="text-[11px] mb-3" style={{ color: '#5a6270' }}>
              Capital-aware sizing is not active yet. Current live sizing still uses score tiers and lot cap.
            </p>
            <div className="p-4 text-[11px]" style={{ background: '#111318', border: '1px solid #1e222c' }}>
              <span style={{ color: '#4da6ff' }}>f*</span> = (p × b − q) / b × 0.5 × regime_mult<br/>
              <span className="text-[10px]" style={{ color: '#3d4450' }}>Train after stable rolling win/loss stats exist.</span>
            </div>
            <div className="grid grid-cols-3 gap-4 mt-4 text-[11px]">
              <div><span style={{ color: '#5a6270' }}>Capital</span><p className="font-semibold" style={{ color: '#c8cdd5' }}>{money(status.kelly?.initial_capital)}</p></div>
              <div><span style={{ color: '#5a6270' }}>Lot Size</span><p className="font-semibold" style={{ color: '#c8cdd5' }}>{status.kelly?.lot_size ?? 65}</p></div>
              <div><span style={{ color: '#5a6270' }}>Max Lots</span><p className="font-semibold" style={{ color: '#c8cdd5' }}>{status.kelly?.max_lots ?? 3}</p></div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
