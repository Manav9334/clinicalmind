import React, { useState, useEffect } from "react";
import axios from "axios";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, BarChart, Bar, PieChart, Pie, Cell, Legend,
} from "recharts";

const API = process.env.REACT_APP_API_URL || "http://localhost:8000";
const COLORS = { LOW: "#22c55e", MEDIUM: "#f59e0b", HIGH: "#ef4444" };
const RAMP   = ["#3b82f6", "#8b5cf6", "#ec4899", "#f59e0b", "#10b981"];

// ── Utility components ────────────────────────────────────────────────────
function Badge({ tier }) {
  const bg = { LOW: "#dcfce7", MEDIUM: "#fef9c3", HIGH: "#fee2e2" }[tier] || "#f3f4f6";
  const color = { LOW: "#15803d", MEDIUM: "#92400e", HIGH: "#991b1b" }[tier] || "#374151";
  return (
    <span style={{ background: bg, color, padding: "2px 10px", borderRadius: 12,
                   fontSize: 12, fontWeight: 600 }}>
      {tier}
    </span>
  );
}

function Card({ title, children, style = {} }) {
  return (
    <div style={{ background: "#fff", borderRadius: 12, padding: 20,
                  boxShadow: "0 1px 4px rgba(0,0,0,0.08)", ...style }}>
      {title && <h3 style={{ fontSize: 15, fontWeight: 600, color: "#1e293b",
                             marginBottom: 14 }}>{title}</h3>}
      {children}
    </div>
  );
}

function Stat({ label, value, sub, color = "#1e293b" }) {
  return (
    <div style={{ textAlign: "center" }}>
      <div style={{ fontSize: 28, fontWeight: 700, color }}>{value}</div>
      <div style={{ fontSize: 13, color: "#64748b", marginTop: 2 }}>{label}</div>
      {sub && <div style={{ fontSize: 11, color: "#94a3b8" }}>{sub}</div>}
    </div>
  );
}

// ── Risk Predictor Panel ──────────────────────────────────────────────────
function RiskPredictor() {
  const [form, setForm] = useState({
    age: 65, gender: "M", length_of_stay: 7,
    heart_rate_mean: 88, systolic_bp_mean: 145, spo2_mean: 93,
    creatinine_mean: 1.8, glucose_mean: 180, BNP_mean: 650,
    abnormal_lab_count: 4, ews_events: 3,
    nlp_high_risk_terms: 2, nlp_comorbidities: 3,
    temperature_mean: 37.8, WBC_mean: 12.0,
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]   = useState("");

  const fields = [
    { key: "age",              label: "Age",              type: "number" },
    { key: "gender",           label: "Gender (M/F)",     type: "text"   },
    { key: "length_of_stay",   label: "Length of Stay (d)", type: "number" },
    { key: "heart_rate_mean",  label: "Mean Heart Rate",  type: "number" },
    { key: "systolic_bp_mean", label: "Systolic BP",      type: "number" },
    { key: "spo2_mean",        label: "Mean SpO2 (%)",    type: "number" },
    { key: "creatinine_mean",  label: "Creatinine",       type: "number" },
    { key: "glucose_mean",     label: "Glucose",          type: "number" },
    { key: "BNP_mean",         label: "BNP",              type: "number" },
    { key: "abnormal_lab_count", label: "Abnormal Labs",  type: "number" },
    { key: "ews_events",       label: "EWS Events",       type: "number" },
    { key: "nlp_high_risk_terms", label: "High-risk Terms", type: "number" },
    { key: "nlp_comorbidities",   label: "Comorbidities", type: "number" },
  ];

  const handleSubmit = async () => {
    setLoading(true); setError("");
    try {
      const payload = { ...form };
      Object.keys(payload).forEach(k => {
        if (k !== "gender") payload[k] = Number(payload[k]);
      });
      const { data } = await axios.post(`${API}/predict/risk`, payload);
      setResult(data);
    } catch (e) {
      setError(e.response?.data?.detail || "Prediction failed — is the model trained?");
    }
    setLoading(false);
  };

  const score = result ? Math.round(result.risk_score * 100) : 0;

  return (
    <Card title="30-Day Readmission Risk Predictor">
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginBottom: 16 }}>
        {fields.map(f => (
          <div key={f.key}>
            <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 3 }}>
              {f.label}
            </label>
            <input
              type={f.type}
              value={form[f.key]}
              onChange={e => setForm({ ...form, [f.key]: e.target.value })}
              style={{ width: "100%", padding: "6px 10px", border: "1px solid #e2e8f0",
                       borderRadius: 8, fontSize: 13 }}
            />
          </div>
        ))}
      </div>
      <button
        onClick={handleSubmit}
        disabled={loading}
        style={{ background: "#3b82f6", color: "#fff", border: "none", borderRadius: 8,
                 padding: "10px 28px", fontSize: 14, fontWeight: 600, cursor: "pointer" }}
      >
        {loading ? "Predicting…" : "Predict Risk"}
      </button>

      {error && <div style={{ color: "#ef4444", marginTop: 12, fontSize: 13 }}>{error}</div>}

      {result && (
        <div style={{ marginTop: 20, padding: 16, background: "#f8fafc",
                      borderRadius: 10, borderLeft: `4px solid ${COLORS[result.risk_tier]}` }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10 }}>
            <div style={{ fontSize: 36, fontWeight: 800, color: COLORS[result.risk_tier] }}>
              {score}%
            </div>
            <div>
              <Badge tier={result.risk_tier} />
              <div style={{ fontSize: 12, color: "#64748b", marginTop: 4 }}>Readmission Risk</div>
            </div>
          </div>
          {/* Score bar */}
          <div style={{ height: 8, background: "#e2e8f0", borderRadius: 4, marginBottom: 12 }}>
            <div style={{ height: "100%", width: `${score}%`,
                          background: COLORS[result.risk_tier], borderRadius: 4, transition: "width 0.6s" }} />
          </div>
          <div style={{ fontSize: 13, color: "#475569" }}>{result.interpretation}</div>
        </div>
      )}
    </Card>
  );
}

// ── Patient Table ─────────────────────────────────────────────────────────
function PatientTable({ onSelect }) {
  const [patients, setPatients] = useState([]);
  const [total, setTotal]       = useState(0);
  const [page, setPage]         = useState(0);
  const limit = 8;

  useEffect(() => {
    axios.get(`${API}/patients?limit=${limit}&offset=${page * limit}`)
      .then(r => { setPatients(r.data.patients); setTotal(r.data.total); })
      .catch(() => {});
  }, [page]);

  const tierFor = row => {
    const los = row.length_of_stay || 0;
    return los >= 10 ? "HIGH" : los >= 5 ? "MEDIUM" : "LOW";
  };

  return (
    <Card title={`Patients (${total} total)`}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
        <thead>
          <tr style={{ borderBottom: "2px solid #e2e8f0" }}>
            {["ID", "Age", "Gender", "LOS (d)", "Diagnosis", "Risk"].map(h => (
              <th key={h} style={{ padding: "8px 10px", textAlign: "left",
                                   color: "#64748b", fontWeight: 600 }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {patients.map((p, i) => (
            <tr
              key={p.patient_id}
              onClick={() => onSelect(p.patient_id)}
              style={{ borderBottom: "1px solid #f1f5f9", cursor: "pointer",
                       background: i % 2 === 0 ? "#fff" : "#fafafa" }}
              onMouseEnter={e => e.currentTarget.style.background = "#eff6ff"}
              onMouseLeave={e => e.currentTarget.style.background = i % 2 === 0 ? "#fff" : "#fafafa"}
            >
              <td style={{ padding: "9px 10px", fontWeight: 600, color: "#3b82f6" }}>{p.patient_id}</td>
              <td style={{ padding: "9px 10px" }}>{p.age}</td>
              <td style={{ padding: "9px 10px" }}>{p.gender}</td>
              <td style={{ padding: "9px 10px" }}>{p.length_of_stay}</td>
              <td style={{ padding: "9px 10px", maxWidth: 140, overflow: "hidden",
                           textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {p.primary_diagnosis}
              </td>
              <td style={{ padding: "9px 10px" }}><Badge tier={tierFor(p)} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 12,
                    alignItems: "center" }}>
        <span style={{ fontSize: 12, color: "#94a3b8" }}>
          Page {page + 1} of {Math.ceil(total / limit)}
        </span>
        <div style={{ display: "flex", gap: 8 }}>
          {[{ label: "← Prev", action: () => setPage(p => Math.max(0, p - 1)), disabled: page === 0 },
            { label: "Next →", action: () => setPage(p => p + 1),
              disabled: (page + 1) * limit >= total }].map(btn => (
            <button
              key={btn.label}
              onClick={btn.action}
              disabled={btn.disabled}
              style={{ padding: "6px 14px", borderRadius: 6, border: "1px solid #e2e8f0",
                       background: btn.disabled ? "#f8fafc" : "#fff", cursor: btn.disabled ? "default" : "pointer",
                       fontSize: 12, color: btn.disabled ? "#cbd5e1" : "#374151" }}
            >
              {btn.label}
            </button>
          ))}
        </div>
      </div>
    </Card>
  );
}

// ── Patient Detail ─────────────────────────────────────────────────────────
function PatientDetail({ patientId, onClose }) {
  const [data, setData]     = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!patientId) return;
    setLoading(true);
    axios.get(`${API}/patients/${patientId}`)
      .then(r => { setData(r.data); setLoading(false); })
      .catch(() => setLoading(false));
  }, [patientId]);

  if (loading) return <Card><div style={{ textAlign: "center", padding: 30, color: "#64748b" }}>Loading…</div></Card>;
  if (!data)   return null;

  const vitalsChartData = (data.recent_vitals || []).map((v, i) => ({
    t: `T${i + 1}`,
    HR:  v.heart_rate,
    SBP: v.systolic_bp,
    SpO2: v.spo2,
  }));

  const labsChartData = (data.labs || [])
    .filter((_, i) => i < 6)
    .map(l => ({ name: l.test_name, value: l.value, flag: l.flag }));

  return (
    <Card title={`Patient ${patientId}`} style={{ position: "relative" }}>
      <button
        onClick={onClose}
        style={{ position: "absolute", top: 16, right: 16, background: "none",
                 border: "none", fontSize: 18, cursor: "pointer", color: "#64748b" }}
      >✕</button>

      {/* Patient meta */}
      <div style={{ display: "flex", gap: 24, marginBottom: 20, flexWrap: "wrap" }}>
        {[
          ["Age", data.patient?.age],
          ["Gender", data.patient?.gender],
          ["LOS", `${data.patient?.length_of_stay}d`],
          ["Diagnosis", data.patient?.primary_diagnosis],
          ["Readmitted", data.patient?.readmitted_30d ? "Yes" : "No"],
        ].map(([label, val]) => (
          <div key={label}>
            <div style={{ fontSize: 11, color: "#64748b" }}>{label}</div>
            <div style={{ fontSize: 14, fontWeight: 600, color: "#1e293b" }}>{val}</div>
          </div>
        ))}
      </div>

      {/* Vitals chart */}
      {vitalsChartData.length > 0 && (
        <>
          <div style={{ fontSize: 13, fontWeight: 600, color: "#475569", marginBottom: 8 }}>Vitals Trend</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={vitalsChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="t" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Line type="monotone" dataKey="HR"   stroke="#ef4444" dot={false} strokeWidth={2} />
              <Line type="monotone" dataKey="SBP"  stroke="#3b82f6" dot={false} strokeWidth={2} />
              <Line type="monotone" dataKey="SpO2" stroke="#22c55e" dot={false} strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </>
      )}

      {/* Labs */}
      {labsChartData.length > 0 && (
        <>
          <div style={{ fontSize: 13, fontWeight: 600, color: "#475569", margin: "16px 0 8px" }}>Lab Results</div>
          <ResponsiveContainer width="100%" height={150}>
            <BarChart data={labsChartData} layout="vertical">
              <XAxis type="number" tick={{ fontSize: 11 }} />
              <YAxis dataKey="name" type="category" tick={{ fontSize: 11 }} width={110} />
              <Tooltip />
              <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                {labsChartData.map((entry, i) => (
                  <Cell key={i} fill={entry.flag === "H" ? "#ef4444" : entry.flag === "L" ? "#f59e0b" : "#3b82f6"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div style={{ fontSize: 11, color: "#94a3b8", marginTop: 4 }}>
            🔴 High &nbsp; 🟡 Low &nbsp; 🔵 Normal
          </div>
        </>
      )}

      {/* Clinical note */}
      {data.patient?.clinical_note && (
        <div style={{ marginTop: 16, padding: 12, background: "#f8fafc",
                      borderRadius: 8, fontSize: 13, color: "#475569",
                      borderLeft: "3px solid #3b82f6", lineHeight: 1.6 }}>
          <div style={{ fontWeight: 600, marginBottom: 4, fontSize: 12 }}>Clinical Note</div>
          {data.patient.clinical_note}
        </div>
      )}
    </Card>
  );
}

// ── Clinical Agent Chat ────────────────────────────────────────────────────
function AgentChat() {
  const [messages, setMessages] = useState([
    { role: "assistant", text: "Hello! I'm ClinicalMind. Ask me about treatment protocols, clinical guidelines, or patient management questions." }
  ]);
  const [input, setInput]   = useState("");
  const [loading, setLoading] = useState(false);
  const chatRef = React.useRef(null);

  useEffect(() => {
    if (chatRef.current) chatRef.current.scrollTop = chatRef.current.scrollHeight;
  }, [messages]);

  const send = async () => {
    if (!input.trim() || loading) return;
    const q = input.trim();
    setMessages(m => [...m, { role: "user", text: q }]);
    setInput("");
    setLoading(true);
    try {
      const { data } = await axios.post(`${API}/agent/query`, { question: q });
      setMessages(m => [...m, { role: "assistant", text: data.answer,
                                disclaimer: data.disclaimer }]);
    } catch {
      setMessages(m => [...m, { role: "assistant", text: "Error contacting the agent. Please try again." }]);
    }
    setLoading(false);
  };

  return (
    <Card title="Clinical AI Agent (RAG + LLM)" style={{ display: "flex", flexDirection: "column", height: 480 }}>
      <div ref={chatRef} style={{ flex: 1, overflowY: "auto", padding: "4px 0",
                                   display: "flex", flexDirection: "column", gap: 10 }}>
        {messages.map((m, i) => (
          <div key={i} style={{ display: "flex", justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
            <div style={{
              maxWidth: "80%", padding: "10px 14px", borderRadius: 12,
              background: m.role === "user" ? "#3b82f6" : "#f1f5f9",
              color: m.role === "user" ? "#fff" : "#1e293b",
              fontSize: 13, lineHeight: 1.6,
              borderBottomRightRadius: m.role === "user" ? 2 : 12,
              borderBottomLeftRadius:  m.role === "assistant" ? 2 : 12,
            }}>
              <div style={{ whiteSpace: "pre-wrap" }}>{m.text}</div>
              {m.disclaimer && (
                <div style={{ fontSize: 11, marginTop: 8, opacity: 0.65, fontStyle: "italic" }}>
                  {m.disclaimer}
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div style={{ display: "flex" }}>
            <div style={{ padding: "10px 14px", background: "#f1f5f9", borderRadius: 12,
                          fontSize: 13, color: "#64748b" }}>Thinking…</div>
          </div>
        )}
      </div>

      {/* Suggested questions */}
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", margin: "10px 0 8px" }}>
        {["Sepsis management?", "Heart failure treatment?", "DKA protocol?"].map(q => (
          <button
            key={q}
            onClick={() => setInput(q)}
            style={{ fontSize: 11, padding: "4px 10px", borderRadius: 20, border: "1px solid #bfdbfe",
                     background: "#eff6ff", color: "#3b82f6", cursor: "pointer" }}
          >
            {q}
          </button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 8 }}>
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === "Enter" && send()}
          placeholder="Ask a clinical question…"
          style={{ flex: 1, padding: "10px 14px", borderRadius: 8, border: "1px solid #e2e8f0",
                   fontSize: 13 }}
        />
        <button
          onClick={send}
          disabled={loading || !input.trim()}
          style={{ padding: "10px 20px", background: "#3b82f6", color: "#fff",
                   border: "none", borderRadius: 8, fontWeight: 600, fontSize: 13,
                   cursor: "pointer", opacity: loading || !input.trim() ? 0.5 : 1 }}
        >
          Send
        </button>
      </div>
    </Card>
  );
}

// ── Overview stats ─────────────────────────────────────────────────────────
function OverviewStats() {
  const [stats, setStats] = useState({ total: 0, high: 0, medium: 0, low: 0 });

  useEffect(() => {
    axios.get(`${API}/patients?limit=500`)
      .then(r => {
        const pts = r.data.patients || [];
        const total = r.data.total || 0;
        const high   = pts.filter(p => p.length_of_stay >= 10).length;
        const medium = pts.filter(p => p.length_of_stay >= 5 && p.length_of_stay < 10).length;
        const low    = pts.length - high - medium;
        setStats({ total, high, medium, low });
      })
      .catch(() => {});
  }, []);

  const pieData = [
    { name: "HIGH",   value: stats.high   },
    { name: "MEDIUM", value: stats.medium },
    { name: "LOW",    value: stats.low    },
  ];

  return (
    <Card title="Patient Risk Overview">
      <div style={{ display: "flex", justifyContent: "space-around", marginBottom: 20 }}>
        <Stat label="Total Patients" value={stats.total} />
        <Stat label="High Risk"   value={stats.high}   color="#ef4444" />
        <Stat label="Medium Risk" value={stats.medium} color="#f59e0b" />
        <Stat label="Low Risk"    value={stats.low}    color="#22c55e" />
      </div>
      <ResponsiveContainer width="100%" height={160}>
        <PieChart>
          <Pie data={pieData} cx="50%" cy="50%" outerRadius={65} dataKey="value" label={({ name, percent }) =>
            `${name} ${(percent * 100).toFixed(0)}%`
          } labelLine={false}>
            {pieData.map((entry) => (
              <Cell key={entry.name} fill={COLORS[entry.name]} />
            ))}
          </Pie>
          <Tooltip />
        </PieChart>
      </ResponsiveContainer>
    </Card>
  );
}

// ── App shell ─────────────────────────────────────────────────────────────
export default function App() {
  const [tab, setTab]             = useState("dashboard");
  const [selectedPatient, setSelectedPatient] = useState(null);

  const tabs = [
    { id: "dashboard", label: "🏠 Dashboard" },
    { id: "patients",  label: "👥 Patients"  },
    { id: "risk",      label: "🎯 Risk Predictor" },
    { id: "agent",     label: "🤖 Clinical Agent" },
  ];

  return (
    <div style={{ minHeight: "100vh", background: "#f0f4f8" }}>
      {/* Navbar */}
      <nav style={{ background: "#1e293b", padding: "0 24px",
                    display: "flex", alignItems: "center", gap: 0, height: 56 }}>
        <div style={{ color: "#fff", fontWeight: 700, fontSize: 18, marginRight: 32 }}>
          🏥 ClinicalMind
        </div>
        {tabs.map(t => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            style={{
              background: tab === t.id ? "#3b82f6" : "transparent",
              color: tab === t.id ? "#fff" : "#94a3b8",
              border: "none", padding: "8px 16px", borderRadius: 8,
              cursor: "pointer", fontSize: 13, fontWeight: 500,
              transition: "all 0.15s",
            }}
          >
            {t.label}
          </button>
        ))}
        <div style={{ marginLeft: "auto", color: "#64748b", fontSize: 12 }}>
          XCaliber Health — ClinicalMind v1.0
        </div>
      </nav>

      <main style={{ padding: 24, maxWidth: 1200, margin: "0 auto" }}>
        {tab === "dashboard" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
            <OverviewStats />
            <AgentChat />
            <div style={{ gridColumn: "1 / -1" }}>
              <PatientTable onSelect={pid => { setSelectedPatient(pid); setTab("patients"); }} />
            </div>
          </div>
        )}

        {tab === "patients" && (
          <div style={{ display: "grid", gridTemplateColumns: selectedPatient ? "1fr 1fr" : "1fr", gap: 20 }}>
            <PatientTable onSelect={setSelectedPatient} />
            {selectedPatient && (
              <PatientDetail patientId={selectedPatient} onClose={() => setSelectedPatient(null)} />
            )}
          </div>
        )}

        {tab === "risk" && <RiskPredictor />}
        {tab === "agent" && <AgentChat />}
      </main>
    </div>
  );
}
