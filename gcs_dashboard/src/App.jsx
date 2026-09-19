// gcs_dashboard/src/App.jsx
import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import { Activity, ShieldCheck, AlertTriangle, ShieldAlert, Wrench, RefreshCw } from 'lucide-react';

const API_BASE_URL = 'http://127.0.0.1:8000';

export default function App() {
  const [frameIndex, setFrameIndex] = useState(10);
  const [telemetry, setTelemetry] = useState(null);
  const [agentOutput, setAgentOutput] = useState(null);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);

  // Fetch telemetry frame and evaluate agent
  const fetchTelemetryAndEvaluate = async (index) => {
    setLoading(true);
    try {
      // 1. Fetch frame telemetry
      const frameRes = await axios.get(`${API_BASE_URL}/api/telemetry/frame?index=${index}`);
      const frameData = frameRes.data.data;
      setTelemetry(frameData);

      // Append historical EGT drift point
      setHistory((prev) => [
        ...prev.slice(-15),
        {
          time: `F-${index}`,
          actual: frameData.actual_egt,
          expected: frameData.expected_egt,
          residual: frameData.egt_residual
        }
      ]);

      // 2. Trigger LangGraph Agent Evaluation
      const agentRes = await axios.post(`${API_BASE_URL}/api/agent/evaluate`, {
        frame_index: index
      });
      setAgentOutput(agentRes.data.agent_evaluation);
    } catch (err) {
      console.error('API Connection Error:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchTelemetryAndEvaluate(frameIndex);
  }, [frameIndex]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6 font-mono">
      {/* HEADER */}
      <header className="flex justify-between items-center border-b border-slate-800 pb-4 mb-6">
        <div>
          <h1 className="text-2xl font-bold text-cyan-400 flex items-center gap-2">
            <Activity className="w-6 h-6" /> AERIS GCS COCKPIT DASHBOARD
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            MALE UAV Piston Engine Digital Twin & LangGraph Decision Engine
          </p>
        </div>
        {telemetry && (
          <div className="flex items-center gap-3">
            <span className={`px-3 py-1 rounded text-xs font-bold border ${
              telemetry.engine_state === 'CRITICAL' ? 'bg-red-950 text-red-400 border-red-800' :
              telemetry.engine_state === 'WARNING' ? 'bg-amber-950 text-amber-400 border-amber-800' :
              'bg-emerald-950 text-emerald-400 border-emerald-800'
            }`}>
              ENGINE STATE: {telemetry.engine_state}
            </span>
          </div>
        )}
      </header>

      {/* CONTROLS: FRAME SLIDER */}
      <div className="bg-slate-900 border border-slate-800 p-4 rounded-lg mb-6 flex items-center gap-6">
        <label className="text-sm text-slate-300 font-bold whitespace-nowrap">
          Telemetry Frame Index: {frameIndex}
        </label>
        <input
          type="range"
          min="0"
          max="1000"
          value={frameIndex}
          onChange={(e) => setFrameIndex(Number(e.target.value))}
          className="w-full accent-cyan-500 cursor-pointer"
        />
        <button
          onClick={() => fetchTelemetryAndEvaluate(frameIndex)}
          className="bg-cyan-600 hover:bg-cyan-500 text-white px-4 py-2 rounded text-xs flex items-center gap-1"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} /> Refresh
        </button>
      </div>

      {telemetry && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* PANEL 1: PERSON 1 RUL & DEGRADATION METRICS */}
          <div className="bg-slate-900 border border-slate-800 p-5 rounded-lg">
            <h2 className="text-sm font-bold text-cyan-400 mb-4 flex items-center gap-2">
              <ShieldAlert className="w-4 h-4" /> REPLACEMENT & DEGRADATION (PERSON 1)
            </h2>
            
            {/* RUL Progress Bar */}
            <div className="mb-6">
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-400">Remaining Useful Life (RUL)</span>
                <span className="font-bold text-cyan-300">
                  {telemetry.rul_percent !== null ? `${telemetry.rul_percent.toFixed(1)}%` : 'N/A'}
                </span>
              </div>
              <div className="w-full bg-slate-800 h-3 rounded-full overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 ${
                    (telemetry.rul_percent || 100) < 30 ? 'bg-red-500' :
                    (telemetry.rul_percent || 100) < 60 ? 'bg-amber-500' : 'bg-cyan-500'
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, telemetry.rul_percent || 0))}%` }}
                />
              </div>
              <p className="text-[10px] text-slate-500 mt-1">Status: {telemetry.rul_status}</p>
            </div>

            {/* Core Telemetry Readouts */}
            <div className="space-y-3 text-xs">
              <div className="flex justify-between p-2 bg-slate-950 rounded border border-slate-800">
                <span className="text-slate-400">Degradation Index:</span>
                <span className="text-slate-200 font-bold">{telemetry.degradation_index.toFixed(4)}</span>
              </div>
              <div className="flex justify-between p-2 bg-slate-950 rounded border border-slate-800">
                <span className="text-slate-400">Actual EGT:</span>
                <span className="text-amber-400 font-bold">{telemetry.actual_egt.toFixed(1)} °C</span>
              </div>
              <div className="flex justify-between p-2 bg-slate-950 rounded border border-slate-800">
                <span className="text-slate-400">Expected EGT (Digital Twin):</span>
                <span className="text-cyan-400 font-bold">{telemetry.expected_egt.toFixed(1)} °C</span>
              </div>
              <div className="flex justify-between p-2 bg-slate-950 rounded border border-slate-800">
                <span className="text-slate-400">EGT Residual Deviation:</span>
                <span className="text-rose-400 font-bold">{telemetry.egt_residual.toFixed(2)} °C</span>
              </div>
            </div>
          </div>

          {/* PANEL 2: DIGITAL TWIN EGT RESIDUAL DRIFT CHART */}
          <div className="bg-slate-900 border border-slate-800 p-5 rounded-lg">
            <h2 className="text-sm font-bold text-cyan-400 mb-4 flex items-center gap-2">
              <Activity className="w-4 h-4" /> DIGITAL TWIN EGT RESIDUAL TRACKER
            </h2>
            <div className="h-48 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={history}>
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '11px' }} />
                  <Line type="monotone" dataKey="actual" stroke="#f59e0b" name="Actual EGT" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="expected" stroke="#06b6d4" name="Expected EGT" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[10px] text-slate-500 mt-2 text-center">
              Real-time thermal residual tracking against Digital Twin expectations.
            </p>
          </div>

          {/* PANEL 3: LANGGRAPH SOP ACTION & SAFETY JUDGE VERIFICATION */}
          <div className="bg-slate-900 border border-slate-800 p-5 rounded-lg flex flex-col justify-between">
            <div>
              <h2 className="text-sm font-bold text-cyan-400 mb-4 flex items-center gap-2">
                <Wrench className="w-4 h-4" /> LANGGRAPH MAINTENANCE ADVISORY
              </h2>

              {/* Safety Judge Badge */}
              {agentOutput?.safety_judge && (
                <div className={`p-3 rounded border mb-4 text-xs ${
                  agentOutput.safety_judge.is_grounded_in_sop
                    ? 'bg-emerald-950/60 border-emerald-800 text-emerald-300'
                    : 'bg-red-950/60 border-red-800 text-red-300'
                }`}>
                  <div className="flex items-center gap-2 font-bold mb-1">
                    <ShieldCheck className="w-4 h-4" />
                    SAFETY JUDGE: {agentOutput.safety_judge.is_grounded_in_sop ? 'VERIFIED GROUNDED' : 'UNGROUNDED / REJECTED'}
                  </div>
                  <p className="text-[10px] opacity-80">{agentOutput.safety_judge.justification}</p>
                </div>
              )}

              {/* Actionable Maintenance Text */}
              <div className="bg-slate-950 p-3 rounded border border-slate-800 text-xs text-slate-300 whitespace-pre-wrap max-h-48 overflow-y-auto">
                {agentOutput?.recommended_action || agentOutput?.formatted_report || 'Evaluating telemetry frame through LangGraph...'}
              </div>
            </div>

            <div className="mt-4 pt-3 border-t border-slate-800 text-[10px] text-slate-500 flex justify-between">
              <span>Graph Iterations: {agentOutput?.iterations || 1} Pass(es)</span>
              <span>Target: DRDO Airbase GCS</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}