
const { useState, useEffect, useRef, useMemo, useCallback } = React;

// ── BACKEND API CONFIGURATION ──────────────────────────────────────────────
const API = "http://localhost:8001";

async function apiRequest(path, options = {}) {
  const timeoutMs = options.timeout || 12000;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API}${path}`, { ...options, signal: controller.signal });
    clearTimeout(timeoutId);
    const body = await res.json().catch(() => null);
    if (!res.ok || !body) {
      throw new Error(body?.detail || `API request failed with status ${res.status}`);
    }
    return body;
  } catch (err) {
    clearTimeout(timeoutId);
    if (err.name === 'AbortError') {
      throw new Error(options.timeout ? 'Request timed out waiting for AI response. Please retry.' : 'Request timed out. Please verify backend on port 8001.');
    }
    throw err;
  }
}

// ── INLINE LUCIDE SVG ICONS (Reliable, fast, zero network flash) ───────────
function Icon({ name, size = 18, color = "currentColor", className = "" }) {
  const icons = {
    activity: <path d="M22 12h-4l-3 9L9 3l-3 9H2" />,
    heartPulse: <path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z" strokeLinejoin="round"/>,
    stethoscope: <path d="M4.5 3v5a4.5 4.5 0 0 0 9 0V3M18 10v2a6 6 0 0 1-12 0v-2M9 16.5V20a2 2 0 0 0 2 2h2a2 2 0 0 0 2-2v-3.5" />,
    pill: <path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7ZM8.5 8.5l7 7" />,
    zap: <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />,
    microscope: <path d="M6 18h8M3 22h18M14 22a7 7 0 1 0 0-14h-1M9 14h2M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z" />,
    barChart: <path d="M12 20V10M18 20V4M6 20v-4" />,
    home: <path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />,
    user: <path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2M12 7a4 4 0 1 0 0-8 4 4 0 0 0 0 8z" />,
    check: <polyline points="20 6 9 17 4 12" />,
    alertTriangle: <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z M12 9v4 M12 17h.01" />,
    info: <g><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></g>,
    search: <g><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></g>,
    sun: <g><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></g>,
    moon: <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />,
    logOut: <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9" />,
    copy: <g><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" /></g>,
    printer: <g><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></g>,
    chevronRight: <polyline points="9 18 15 12 9 6" />,
    chevronLeft: <polyline points="15 18 9 12 15 6" />,
    sparkles: <path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z" />,
    x: <g><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></g>,
    arrowRight: <g><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></g>,
    refreshCw: <g><path d="M21 2v6h-6M3 12a9 9 0 0 1 15-6.7L21 8M3 22v-6h6M21 12a9 9 0 0 1-15 6.7L3 16"/></g>,
    checkCircle: <g><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></g>,
    clipboard: <g><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1" ry="1"/></g>,
    clock: <g><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></g>,
    filter: <g><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></g>,
    cpu: <g><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></g>
  };

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke={color}
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      {icons[name] || icons.activity}
    </svg>
  );
}

// ── CLINICAL PATIENT PRESETS & TEMPLATES ───────────────────────────────────
const PATIENT_PRESETS = [
  {
    id: "uncontrolled_metformin",
    name: "On Metformin, Uncontrolled",
    desc: "57 yr M, HbA1c 7.4%, Glucose 195, non-adherent",
    badge: "Most Common",
    data: {
      age: 57, gender: 1, bmi: 26.5, hba1c_v1: 7.4, glucose_v1: 195, bp_v1: 132,
      metformin_v1: 1, sulfonylurea_v1: 0, dpp4_v1: 0, sglt2_v1: 0, insulin_v1: 0,
      adherence: 0, diet: 0, exercise: 0
    }
  },
  {
    id: "newly_diagnosed",
    name: "Newly Diagnosed (Adherent)",
    desc: "50 yr F, BMI 27.2, HbA1c 7.1%, active lifestyle",
    badge: "Favorable",
    data: {
      age: 50, gender: 0, bmi: 27.2, hba1c_v1: 7.1, glucose_v1: 160, bp_v1: 125,
      metformin_v1: 1, sulfonylurea_v1: 0, dpp4_v1: 0, sglt2_v1: 0, insulin_v1: 0,
      adherence: 1, diet: 1, exercise: 1
    }
  },
  {
    id: "combination_dual",
    name: "Dual Therapy + Modest Control",
    desc: "62 yr M, Metformin + DPP-4, HbA1c 7.9%",
    badge: "Combination",
    data: {
      age: 62, gender: 1, bmi: 29.1, hba1c_v1: 7.9, glucose_v1: 205, bp_v1: 136,
      metformin_v1: 2, sulfonylurea_v1: 0, dpp4_v1: 1, sglt2_v1: 0, insulin_v1: 0,
      adherence: 1, diet: 0, exercise: 0
    }
  },
  {
    id: "elderly_highrisk",
    name: "Elderly High-Risk (Polypharmacy)",
    desc: "71 yr F, HbA1c 8.8%, Glucose 240, BP 148",
    badge: "Complex",
    data: {
      age: 71, gender: 0, bmi: 31.8, hba1c_v1: 8.8, glucose_v1: 240, bp_v1: 148,
      metformin_v1: 2, sulfonylurea_v1: 1, dpp4_v1: 1, sglt2_v1: 0, insulin_v1: 1,
      adherence: 0, diet: 0, exercise: 0
    }
  }
];

const DEFAULT_PATIENT = PATIENT_PRESETS[0].data;
const ACTIVE_PATIENT_KEY = "cause2cure_active_patient_v2";
const RECENT_PATIENTS_KEY = "cause2cure_recent_patients_v2";

// ── NATURAL LANGUAGE / CLINICAL NOTE PARSER ────────────────────────────────
function parseClinicalSnippet(text) {
  if (!text || typeof text !== 'string') return null;
  const t = text.toLowerCase();
  const parsed = {};

  // Age (e.g., 50 yo, 50yo, age 50, 50m, 50f)
  const ageMatch = t.match(/\b(?:age\s*[:=]?\s*|(\d{2})\s*(?:yo|yr|years?|[mf]\b))(\d{1,2})?\b/i);
  if (ageMatch) {
    const val = Number(ageMatch[1] || ageMatch[2]);
    if (val >= 18 && val <= 100) parsed.age = val;
  }

  // Gender
  if (/\b(?:male|man|\b1m\b|\bm\b)\b/i.test(t) && !/\bfemale\b/i.test(t)) parsed.gender = 1;
  else if (/\b(?:female|woman|\bf\b)\b/i.test(t)) parsed.gender = 0;

  // BMI
  const bmiMatch = t.match(/\bbmi\s*[:=]?\s*(\d{1,2}(?:\.\d+)?)\b/i);
  if (bmiMatch) parsed.bmi = parseFloat(bmiMatch[1]);

  // HbA1c
  const a1cMatch = t.match(/\b(?:hba1c|a1c)\s*[:=]?\s*(\d{1,2}(?:\.\d+)?)\s*%?/i);
  if (a1cMatch) parsed.hba1c_v1 = parseFloat(a1cMatch[1]);

  // Glucose
  const gluMatch = t.match(/\b(?:glucose|fbg|bsl|sugar)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\b/i);
  if (gluMatch) parsed.glucose_v1 = parseFloat(gluMatch[1]);

  // Blood Pressure
  const bpMatch = t.match(/\b(?:bp|blood\s*pressure)\s*[:=]?\s*(\d{2,3})(?:\s*[\/]\s*(\d{2,3}))?\b/i);
  if (bpMatch) parsed.bp_v1 = parseFloat(bpMatch[1]);

  // Medications
  if (/metformin/i.test(t)) parsed.metformin_v1 = 1;
  if (/sulfonylurea|glipizide|glimepiride/i.test(t)) parsed.sulfonylurea_v1 = 1;
  if (/dpp4|dpp-4|sitagliptin/i.test(t)) parsed.dpp4_v1 = 1;
  if (/sglt2|sglt-2|empagliflozin|dapagliflozin/i.test(t)) parsed.sglt2_v1 = 1;
  if (/insulin/i.test(t)) parsed.insulin_v1 = 1;

  // Lifestyle
  if (/\badherent|good adherence\b/i.test(t)) parsed.adherence = 1;
  else if (/\bnon-adherent|poor adherence|no adherence\b/i.test(t)) parsed.adherence = 0;

  if (/\bhealthy diet|diet compliant|diet:? 1\b/i.test(t)) parsed.diet = 1;
  if (/\bexercise|regular activity|exercise:? 1\b/i.test(t)) parsed.exercise = 1;

  return Object.keys(parsed).length > 0 ? parsed : null;
}

// ── PHASE 1 & 2: LOGIN COMPONENT (Polished, High-Trust Clinical Auth) ──────
function LoginView({ onLogin }) {
  const [username, setUsername] = useState('demo-user');
  const [password, setPassword] = useState('synthetic-demo-only');
  const [showPw, setShowPw] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [liveStats, setLiveStats] = useState(null);

  useEffect(() => {
    apiRequest('/stats')
      .then(s => setLiveStats(s))
      .catch(() => {});
  }, []);

  const handleSubmit = (e) => {
    e?.preventDefault();
    setLoading(true);
    setError('');
    setTimeout(() => {
      if (username === 'demo-user' && password === 'synthetic-demo-only') {
        onLogin({ name: 'Dr. Sharma', role: 'Endocrinologist', id: 'DOC-8842' });
      } else {
        setError('Invalid clinical credentials. Please use doctor / cdss2024');
        setLoading(false);
      }
    }, 450);
  };

  const handleDemoFill = () => {
    setUsername('demo-user');
    setPassword('synthetic-demo-only');
    setError('');
  };

  return (
    <div className="login-page">
      <div className="login-hero">
        <div>
          <div style={{display:'flex',alignItems:'center',gap:12}}>
            <div className="brand-logo" style={{width:42,height:42,fontSize:20}}>C2C</div>
            <div>
              <div style={{fontSize:22,fontWeight:700,letterSpacing:'-0.02em'}}>CAUSE2CURE</div>
              <div style={{fontSize:12,color:'rgba(255,255,255,0.6)',letterSpacing:'0.06em',textTransform:'uppercase',fontWeight:600}}>
                Type 2 Diabetes Clinical Decision Support
              </div>
            </div>
          </div>

          <div style={{marginTop:36,maxWidth:520}}>
            <h1 style={{fontSize:32,fontWeight:700,lineHeight:1.25}}>
              Precision Decision Support for Glycaemic Control
            </h1>
            <p style={{marginTop:12,color:'rgba(255,255,255,0.7)',fontSize:15,lineHeight:1.6}}>
              Evidence-aligned predictive modeling, unsupervised patient phenotyping, and doubly robust causal estimation designed for clinical clarity.
            </p>
          </div>

          <div className="login-features-grid">
            <div className="login-feature-card">
              <div style={{color:'var(--primary)',display:'flex',alignItems:'center',gap:8,marginBottom:6,fontWeight:600}}>
                <Icon name="heartPulse" size={16} /> Treatment Prediction
              </div>
              <div style={{fontSize:12.5,color:'rgba(255,255,255,0.65)',lineHeight:1.5}}>
                Random Forest classifier with SMOTE balance, predicting baseline response with 0.7341 ROC-AUC.
              </div>
            </div>
            <div className="login-feature-card">
              <div style={{color:'#38bdf8',display:'flex',alignItems:'center',gap:8,marginBottom:6,fontWeight:600}}>
                <Icon name="microscope" size={16} /> Doubly Robust Causal
              </div>
              <div style={{fontSize:12.5,color:'rgba(255,255,255,0.65)',lineHeight:1.5}}>
                Cross-fitted AIPW + EconML X-Learner conditional add-on effects across 5 major drug classes.
              </div>
            </div>
            <div className="login-feature-card">
              <div style={{color:'#34d399',display:'flex',alignItems:'center',gap:8,marginBottom:6,fontWeight:600}}>
                <Icon name="zap" size={16} /> Counterfactual What-If
              </div>
              <div style={{fontSize:12.5,color:'rgba(255,255,255,0.65)',lineHeight:1.5}}>
                Simulate lifestyle compliance and regimen adjustments to evaluate probable outcome shifts.
              </div>
            </div>
            <div className="login-feature-card">
              <div style={{color:'#fbbf24',display:'flex',alignItems:'center',gap:8,marginBottom:6,fontWeight:600}}>
                <Icon name="sparkles" size={16} /> Stratified Clusters
              </div>
              <div style={{fontSize:12.5,color:'rgba(255,255,255,0.65)',lineHeight:1.5}}>
                KMeans phenotyping grouping patients into 4 clinical phenotypes with distinct response patterns.
              </div>
            </div>
          </div>
        </div>

        <div>
          <div className="login-stat-row">
            <div className="login-stat-card">
              <div className="font-mono" style={{fontSize:18,fontWeight:700}}>
                {liveStats ? liveStats.total_patients.toLocaleString() : '4,200'}
              </div>
              <div style={{fontSize:11,color:'rgba(255,255,255,0.6)'}}>Study Cohort</div>
            </div>
            <div className="login-stat-card">
              <div className="font-mono" style={{fontSize:18,fontWeight:700}}>
                {liveStats?.metrics?.roc_auc ? liveStats.metrics.roc_auc.toFixed(4) : '0.7341'}
              </div>
              <div style={{fontSize:11,color:'rgba(255,255,255,0.6)'}}>ROC-AUC</div>
            </div>
            <div className="login-stat-card">
              <div className="font-mono" style={{fontSize:18,fontWeight:700}}>k = 4</div>
              <div style={{fontSize:11,color:'rgba(255,255,255,0.6)'}}>Phenotypes</div>
            </div>
            <div className="login-stat-card">
              <div className="font-mono" style={{fontSize:18,fontWeight:700}}>
                {liveStats?.champion_version ? `Model ${liveStats.champion_version}` : '14 V1 Features'}
              </div>
              <div style={{fontSize:11,color:'rgba(255,255,255,0.6)'}}>Active Model</div>
            </div>
          </div>
          <div style={{marginTop:16,fontSize:11.5,color:'rgba(255,255,255,0.4)',textAlign:'center'}}>
            DiaCDSS Continuous Learning · Validated Clinician Registry · Baseline Visit 1 Data
          </div>
        </div>
      </div>

      <div className="login-form-pane">
        <div className="login-card">
          <div style={{marginBottom:24}}>
            <h2 style={{fontSize:22,fontWeight:700,letterSpacing:'-0.01em'}}>Clinician Sign In</h2>
            <p style={{fontSize:13,color:'var(--text-muted)',marginTop:4}}>
              Access patient intake, risk stratification, and causal recommendations.
            </p>
          </div>

          <form onSubmit={handleSubmit}>
            <div className="field">
              <label className="field-label" htmlFor="login-username">Clinical Username</label>
              <input
                id="login-username"
                className="input-text"
                autoComplete="username"
                value={username}
                onChange={e=>setUsername(e.target.value)}
                placeholder="demo-user"
                required
              />
            </div>

            <div className="field" style={{marginBottom:18}}>
              <label className="field-label" htmlFor="login-password">
                <span>Password</span>
                <button
                  type="button"
                  style={{fontSize:11,color:'var(--primary)',fontWeight:600}}
                  onClick={()=>setShowPw(!showPw)}
                >
                  {showPw ? 'Hide' : 'Show'}
                </button>
              </label>
              <div className="input-wrap">
                <input
                  id="login-password"
                  type={showPw ? 'text' : 'password'}
                  className="input-text"
                  autoComplete="current-password"
                  value={password}
                  onChange={e=>setPassword(e.target.value)}
                  placeholder="••••••••"
                  required
                />
              </div>
            </div>

            {error && (
              <div style={{
                background:'var(--danger-tint)', border:'1px solid var(--danger-border)',
                color:'var(--danger)', padding:'10px 14px', borderRadius:'var(--radius-sm)',
                fontSize:13, marginBottom:16, display:'flex', alignItems:'center', gap:8
              }}>
                <Icon name="alertTriangle" size={16} /> {error}
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              style={{width:'100%',padding:'11px',fontSize:14}}
              disabled={loading}
            >
              {loading ? (
                <>Loading session…</>
              ) : (
                <>Sign In to Workspace <Icon name="arrowRight" size={16} /></>
              )}
            </button>

            <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginTop:18,paddingTop:14,borderTop:'1px solid var(--border-default)'}}>
              <span style={{fontSize:12,color:'var(--text-muted)'}}>Demo deployment mode</span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleDemoFill}
              >
                Fill Demo Credentials
              </button>
            </div>
          </form>

          <div style={{marginTop:20,fontSize:11.5,color:'var(--text-muted)',lineHeight:1.45,textAlign:'center'}}>
            CAUSE2CURE is an investigational clinical decision support system. All recommendations must be confirmed by a licensed clinician.
          </div>
        </div>
      </div>
    </div>
  );
}

// ── PHASE 3: FAST PATIENT INTAKE & PREDICT PAGE ────────────────────────────
function PredictView({
  patient, onPatientChange, onOpenWhatIf, onOpenAssessment, viewMode, showToast,
  onGoOutcomes, onOpenOutcomeModal, onOutcomeRecorded, stats
}) {
  const [form, setForm] = useState(patient || DEFAULT_PATIENT);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [showPasteModal, setShowPasteModal] = useState(false);
  const [pasteSnippet, setPasteSnippet] = useState('');
  const [pastePreview, setPastePreview] = useState(null);
  const [activePresetId, setActivePresetId] = useState('');

  // Auto-calculated BMI from Height/Weight helpers
  const [heightCm, setHeightCm] = useState(170);
  const [weightKg, setWeightKg] = useState(76.5);
  const [useHeightWeight, setUseHeightWeight] = useState(false);

  // Sync state if global patient changes
  useEffect(() => {
    if (patient) setForm(patient);
  }, [patient]);

  // Handle Height / Weight BMI auto-calc
  const updateBmiFromHeightWeight = (h, w) => {
    if (h > 50 && w > 20) {
      const calculated = parseFloat((w / Math.pow(h / 100, 2)).toFixed(1));
      setForm(prev => ({ ...prev, bmi: calculated }));
    }
  };

  const setField = (key, val) => {
    setForm(prev => {
      const next = { ...prev, [key]: Number(val) };
      // Save draft automatically
      try { localStorage.setItem('cause2cure_patient_draft', JSON.stringify(next)); } catch(_) {}
      return next;
    });
  };

  // Run Prediction
  const runPrediction = async (patientToPredict = form) => {
    setLoading(true);
    setError('');
    try {
      const res = await apiRequest('/predict?persist=true', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patientToPredict)
      });
      setResult(res);
      onPatientChange(patientToPredict);
      showToast('Treatment effectiveness prediction updated & registered', 'success');
      if (onOutcomeRecorded) onOutcomeRecorded();

      // Add to recent patients in localStorage
      try {
        const recent = JSON.parse(localStorage.getItem(RECENT_PATIENTS_KEY) || '[]');
        const updated = [
          { ...patientToPredict, timestamp: Date.now() },
          ...recent.filter(p => p.age !== patientToPredict.age || p.hba1c_v1 !== patientToPredict.hba1c_v1)
        ].slice(0, 8);
        localStorage.setItem(RECENT_PATIENTS_KEY, JSON.stringify(updated));
      } catch(_) {}
    } catch (err) {
      setError(err.message);
      showToast(err.message, 'danger');
    } finally {
      setLoading(false);
    }
  };

  // Keyboard shortcut Ctrl + Enter to generate
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        runPrediction();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [form]);

  // Load preset
  const loadPreset = (preset) => {
    setForm(preset.data);
    setActivePresetId(preset.id);
    onPatientChange(preset.data);
    showToast(`Loaded preset: ${preset.name}`, 'info');
    runPrediction(preset.data);
  };

  // Paste & Parse Handler
  const handleParseSnippet = () => {
    const parsed = parseClinicalSnippet(pasteSnippet);
    if (!parsed) {
      showToast('Could not extract fields from text. Try format: "50M BMI 26.5 HbA1c 7.4 glucose 195 BP 132 on metformin"', 'warning');
      return;
    }
    setPastePreview(parsed);
  };

  const applyParsedSnippet = () => {
    if (!pastePreview) return;
    const merged = { ...form, ...pastePreview };
    setForm(merged);
    onPatientChange(merged);
    setShowPasteModal(false);
    setPasteSnippet('');
    setPastePreview(null);
    showToast(`Successfully extracted ${Object.keys(pastePreview).length} clinical fields`, 'success');
    runPrediction(merged);
  };

  // Calculate completeness
  const completeness = useMemo(() => {
    const fields = ['age', 'gender', 'bmi', 'hba1c_v1', 'glucose_v1', 'bp_v1', 'metformin_v1', 'adherence', 'diet', 'exercise'];
    const filled = fields.filter(k => form[k] !== undefined && form[k] !== null && form[k] !== '').length;
    return { count: filled, total: fields.length, percent: Math.round((filled / fields.length) * 100) };
  }, [form]);

  // BMI Category Chip helper
  const bmiCategory = useMemo(() => {
    const b = form.bmi;
    if (b < 18.5) return { label: 'Underweight', badge: 'badge-info' };
    if (b < 25) return { label: 'Normal Weight', badge: 'badge-success' };
    if (b < 30) return { label: 'Overweight', badge: 'badge-warning' };
    return { label: 'Obese', badge: 'badge-danger' };
  }, [form.bmi]);

  // HbA1c Category helper
  const a1cCategory = useMemo(() => {
    const v = form.hba1c_v1;
    if (v < 5.7) return { label: 'Normal (<5.7%)', badge: 'badge-success' };
    if (v < 6.5) return { label: 'Pre-diabetic (5.7–6.4%)', badge: 'badge-warning' };
    if (v <= 7.0) return { label: 'Target Range (≤7.0%)', badge: 'badge-success' };
    if (v <= 8.5) return { label: 'Elevated (>7.0%)', badge: 'badge-warning' };
    return { label: 'Very High (>8.5%)', badge: 'badge-danger' };
  }, [form.hba1c_v1]);

  return (
    <div>
      {/* ── TOP PATIENT INTAKE TOOLBAR ── */}
      <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:20,flexWrap:'wrap',gap:12}}>
        <div>
          <h1 style={{fontSize:22,fontWeight:700,letterSpacing:'-0.01em'}}>Patient Clinical Intake & Prediction</h1>
          <p style={{fontSize:13,color:'var(--text-muted)'}}>
            Fast baseline parameter entry (Visit 1). Calibrated probabilistic model with patient cluster assignment.
          </p>
        </div>
        <div style={{display:'flex',alignItems:'center',gap:8}}>
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => setShowPasteModal(true)}
            title="Paste unstructured note to auto-extract parameters"
          >
            <Icon name="copy" size={14} /> Paste & Parse Note
          </button>
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => {
              const draft = localStorage.getItem('cause2cure_patient_draft');
              if (draft) {
                setForm(JSON.parse(draft));
                showToast('Draft restored from browser storage', 'info');
              } else {
                showToast('No saved draft found', 'warning');
              }
            }}
          >
            <Icon name="refreshCw" size={14} /> Restore Draft
          </button>
        </div>
      </div>

      {/* ── TEMPLATE PRESET CHIPS BAR ── */}
      <div style={{background:'var(--bg-card)',padding:'12px 16px',borderRadius:'var(--radius-md)',border:'1px solid var(--border-default)',marginBottom:20}}>
        <div style={{display:'flex',alignItems:'center',justifyContent:'space-between',flexWrap:'wrap',gap:10}}>
          <div style={{fontSize:12,fontWeight:600,color:'var(--text-muted)',display:'flex',alignItems:'center',gap:6}}>
            <Icon name="sparkles" size={14} color="var(--primary)" /> FAST PRESETS:
          </div>
          <div style={{display:'flex',alignItems:'center',gap:8,flexWrap:'wrap'}}>
            {PATIENT_PRESETS.map(p => (
              <button
                key={p.id}
                onClick={() => loadPreset(p)}
                style={{
                  padding:'5px 12px', borderRadius:20, fontSize:12, fontWeight:500,
                  border: activePresetId === p.id ? '1.5px solid var(--primary)' : '1px solid var(--border-default)',
                  background: activePresetId === p.id ? 'var(--primary-tint)' : 'var(--bg-muted)',
                  color: activePresetId === p.id ? 'var(--primary)' : 'var(--text-primary)',
                  display:'flex', alignItems:'center', gap:6
                }}
              >
                <span>{p.name}</span>
                <span style={{fontSize:10,opacity:0.75,background:'var(--bg-surface)',padding:'1px 5px',borderRadius:8}}>
                  {p.badge}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ── MAIN TWO-PANE INTAKE WORKSPACE ── */}
      <div className="grid-12">
        {/* LEFT PANE: CLINICAL FORM */}
        <div className="col-span-7" style={{display:'flex',flexDirection:'column',gap:18}}>

          {/* Section 1: Demographics */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <div className="card-title">
                  <Icon name="user" size={17} color="var(--primary)" /> Patient Demographics
                </div>
                <div className="card-subtitle">Age, biological sex, and Body Mass Index</div>
              </div>
              <span className={`badge ${bmiCategory.badge}`}>{bmiCategory.label}</span>
            </div>

            <div className="grid-3">
              <div className="field">
                <label className="field-label">Age (years)</label>
                <div className="stepper-wrap">
                  <button className="stepper-btn" onClick={() => setField('age', Math.max(18, form.age - 1))}>−</button>
                  <input
                    type="number" min="18" max="95" value={form.age}
                    onChange={e => setField('age', e.target.value)}
                    className="font-mono"
                  />
                  <button className="stepper-btn" onClick={() => setField('age', Math.min(95, form.age + 1))}>+</button>
                </div>
              </div>

              <div className="field">
                <label className="field-label">Biological Sex</label>
                <div className="segmented-control" style={{width:'100%'}}>
                  <button
                    className={`segmented-btn ${form.gender === 1 ? 'active' : ''}`}
                    style={{flex:1}}
                    onClick={() => setField('gender', 1)}
                  >
                    Male
                  </button>
                  <button
                    className={`segmented-btn ${form.gender === 0 ? 'active' : ''}`}
                    style={{flex:1}}
                    onClick={() => setField('gender', 0)}
                  >
                    Female
                  </button>
                </div>
              </div>

              <div className="field">
                <div className="field-label">
                  <span>BMI (kg/m²)</span>
                  <button
                    style={{fontSize:10,color:'var(--primary)',fontWeight:600}}
                    onClick={() => setUseHeightWeight(!useHeightWeight)}
                  >
                    {useHeightWeight ? 'Direct BMI' : 'Calc H/W'}
                  </button>
                </div>
                <div className="input-wrap">
                  <input
                    type="number" step="0.1" min="14" max="55"
                    className="input-text font-mono"
                    value={form.bmi}
                    onChange={e => setField('bmi', e.target.value)}
                  />
                  <span className="input-suffix">kg/m²</span>
                </div>
              </div>
            </div>

            {useHeightWeight && (
              <div style={{background:'var(--bg-muted)',padding:12,borderRadius:'var(--radius-sm)',marginTop:10,display:'flex',gap:16}}>
                <div style={{flex:1}}>
                  <div style={{fontSize:11,color:'var(--text-muted)',marginBottom:4}}>Height (cm)</div>
                  <input
                    type="number" className="input-text font-mono" style={{padding:6}}
                    value={heightCm}
                    onChange={e => {
                      const h = Number(e.target.value);
                      setHeightCm(h);
                      updateBmiFromHeightWeight(h, weightKg);
                    }}
                  />
                </div>
                <div style={{flex:1}}>
                  <div style={{fontSize:11,color:'var(--text-muted)',marginBottom:4}}>Weight (kg)</div>
                  <input
                    type="number" step="0.5" className="input-text font-mono" style={{padding:6}}
                    value={weightKg}
                    onChange={e => {
                      const w = Number(e.target.value);
                      setWeightKg(w);
                      updateBmiFromHeightWeight(heightCm, w);
                    }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Section 2: Baseline Labs & Vitals */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <div className="card-title">
                  <Icon name="heartPulse" size={17} color="#0ea5e9" /> Baseline Vitals & Glycaemic Labs (Visit 1)
                </div>
                <div className="card-subtitle">Observed markers before secondary therapy adjustment</div>
              </div>
              <span className={`badge ${a1cCategory.badge}`}>{a1cCategory.label}</span>
            </div>

            <div className="grid-3">
              <div className="field">
                <label className="field-label">HbA1c V1 (%)</label>
                <div className="input-wrap">
                  <input
                    type="number" step="0.1" min="4.0" max="16.0"
                    className="input-text font-mono"
                    value={form.hba1c_v1}
                    onChange={e => setField('hba1c_v1', e.target.value)}
                  />
                  <span className="input-suffix">%</span>
                </div>
                <input
                  type="range" min="5.0" max="12.0" step="0.1"
                  value={form.hba1c_v1}
                  onChange={e => setField('hba1c_v1', e.target.value)}
                  style={{marginTop:6,accentColor:'var(--primary)'}}
                />
              </div>

              <div className="field">
                <label className="field-label">Fasting Glucose (mg/dL)</label>
                <div className="input-wrap">
                  <input
                    type="number" step="1" min="70" max="400"
                    className="input-text font-mono"
                    value={form.glucose_v1}
                    onChange={e => setField('glucose_v1', e.target.value)}
                  />
                  <span className="input-suffix">mg/dL</span>
                </div>
                <div style={{fontSize:11,color:'var(--text-muted)',marginTop:4}}>
                  ≈ {(form.glucose_v1 / 18.0182).toFixed(1)} mmol/L
                </div>
              </div>

              <div className="field">
                <label className="field-label">Systolic BP (mmHg)</label>
                <div className="input-wrap">
                  <input
                    type="number" step="1" min="75" max="220"
                    className="input-text font-mono"
                    value={form.bp_v1}
                    onChange={e => setField('bp_v1', e.target.value)}
                  />
                  <span className="input-suffix">mmHg</span>
                </div>
                <div style={{fontSize:11,color:form.bp_v1 > 130 ? 'var(--warning)' : 'var(--text-muted)',marginTop:4}}>
                  {form.bp_v1 > 130 ? 'Elevated blood pressure' : 'Normal systolic range'}
                </div>
              </div>
            </div>
          </div>

          {/* Section 3: Medication Regimen (Interactive Cards) */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <div className="card-title">
                  <Icon name="pill" size={17} color="#8b5cf6" /> Baseline Pharmacotherapy Regimen
                </div>
                <div className="card-subtitle">Indicates presence of drug regimen state at baseline (0=Absent, 1..3=Active observed state)</div>
              </div>
            </div>

            <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit, minmax(180px, 1fr))',gap:12}}>
              {[
                { key: 'metformin_v1', label: 'Metformin', desc: 'Biguanide' },
                { key: 'sulfonylurea_v1', label: 'Sulfonylurea', desc: 'Secretagogue' },
                { key: 'dpp4_v1', label: 'DPP-4 Inhibitor', desc: 'Incretin enhancer' },
                { key: 'sglt2_v1', label: 'SGLT-2 Inhibitor', desc: 'Glucuretic agent' },
                { key: 'insulin_v1', label: 'Basal Insulin', desc: 'Injectable therapy' }
              ].map(d => {
                const isActive = form[d.key] > 0;
                return (
                  <div key={d.key} className={`drug-card ${isActive ? 'active' : ''}`}>
                    <div className="drug-card-top">
                      <span className="drug-name">
                        <span style={{
                          width:8, height:8, borderRadius:'50%',
                          background: isActive ? 'var(--primary)' : 'var(--border-strong)'
                        }} />
                        {d.label}
                      </span>
                      <button
                        type="button"
                        style={{
                          fontSize:11, fontWeight:600, padding:'2px 8px', borderRadius:10,
                          background: isActive ? 'var(--primary)' : 'var(--bg-muted)',
                          color: isActive ? 'white' : 'var(--text-muted)'
                        }}
                        onClick={() => setField(d.key, isActive ? 0 : 1)}
                      >
                        {isActive ? 'Active' : 'Absent'}
                      </button>
                    </div>
                    <div style={{fontSize:11,color:'var(--text-muted)'}}>{d.desc}</div>

                    {isActive && (
                      <div style={{display:'flex',alignItems:'center',gap:4,marginTop:4}}>
                        <span style={{fontSize:10,color:'var(--text-muted)'}}>State:</span>
                        {[1, 2, 3].map(st => (
                          <button
                            key={st}
                            type="button"
                            style={{
                              flex:1, fontSize:10, fontWeight:600, padding:'3px 0', borderRadius:4,
                              background: form[d.key] === st ? 'var(--primary)' : 'var(--bg-surface)',
                              color: form[d.key] === st ? 'white' : 'var(--text-secondary)',
                              border: '1px solid var(--border-default)'
                            }}
                            onClick={() => setField(d.key, st)}
                          >
                            {st}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Section 4: Lifestyle & Behavioural Compliance */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <div className="card-title">
                  <Icon name="activity" size={17} color="var(--success)" /> Lifestyle & Treatment Adherence
                </div>
                <div className="card-subtitle">Major predictive drivers: non-adherence significantly impacts predicted outcome</div>
              </div>
            </div>

            <div className="grid-3">
              {[
                { key: 'adherence', label: 'Medication Adherence', note: 'Takes doses as scheduled' },
                { key: 'diet', label: 'Dietary Compliance', note: 'Consistent diabetic diet' },
                { key: 'exercise', label: 'Regular Physical Activity', note: 'Meets weekly activity goals' }
              ].map(item => {
                const val = form[item.key] === 1;
                return (
                  <div key={item.key} style={{background:'var(--bg-surface)',border:'1px solid var(--border-default)',borderRadius:'var(--radius-md)',padding:14}}>
                    <div style={{fontSize:13,fontWeight:600,marginBottom:3}}>{item.label}</div>
                    <div style={{fontSize:11,color:'var(--text-muted)',marginBottom:10}}>{item.note}</div>
                    <div style={{display:'flex',gap:8}}>
                      <button
                        type="button"
                        className={`switch-btn ${val ? 'active' : ''}`}
                        onClick={() => setField(item.key, 1)}
                      >
                        <Icon name="check" size={14} /> Yes
                      </button>
                      <button
                        type="button"
                        className={`switch-btn ${!val ? 'inactive' : ''}`}
                        onClick={() => setField(item.key, 0)}
                      >
                        <Icon name="x" size={14} /> No
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* RIGHT PANE: LIVE STICKY SUMMARY & PREDICTION VERDICT */}
        <div className="col-span-5" style={{display:'flex',flexDirection:'column',gap:18}}>
          {/* Action Card */}
          <div className="card" style={{borderColor:'var(--primary-border)',boxShadow:'var(--shadow-md)'}}>
            <div style={{display:'flex',alignItems:'center',justifyContent:'space-between',marginBottom:14}}>
              <div>
                <div style={{fontSize:16,fontWeight:700}}>Evaluation Engine</div>
                <div style={{fontSize:12,color:'var(--text-muted)'}}>Intake completeness: {completeness.percent}%</div>
              </div>
              <div className="badge badge-neutral font-mono">
                {completeness.count}/{completeness.total} Fields
              </div>
            </div>

            <button
              className="btn btn-primary"
              style={{width:'100%',padding:'14px',fontSize:15,borderRadius:'var(--radius-md)'}}
              onClick={() => runPrediction()}
              disabled={loading}
            >
              {loading ? (
                <>Evaluating model…</>
              ) : (
                <>
                  <Icon name="sparkles" size={18} /> Generate AI Prediction
                  <span style={{fontSize:11,opacity:0.8,marginLeft:6,background:'rgba(0,0,0,0.18)',padding:'2px 6px',borderRadius:4}}>
                    Ctrl + Enter
                  </span>
                </>
              )}
            </button>
          </div>

          {/* Prediction Result Display */}
          {result && (
            <div className="card" style={{
              border: result.effective ? '1.5px solid var(--success-border)' : '1.5px solid var(--warning-border)',
              background: result.effective ? 'var(--bg-card)' : 'var(--bg-card)',
              boxShadow: 'var(--shadow-lg)'
            }}>
              <div style={{display:'flex',alignItems:'center',justifyContent:'space-between',marginBottom:18}}>
                <div className="card-title">
                  <Icon name={result.effective ? "check" : "alertTriangle"} size={18} color={result.effective ? "var(--success)" : "var(--warning)"} />
                  Prediction Result
                </div>
                <div style={{display:'flex',alignItems:'center',gap:6}}>
                  <span className="badge badge-neutral font-mono" title="Active Model Champion Version">
                    Model: {result.model_version || 'v1'}
                  </span>
                  <span className={`badge ${result.effective ? 'badge-success' : 'badge-warning'}`}>
                    {result.model_used || 'Random Forest'}
                  </span>
                </div>
              </div>

              {/* Registry Persistence Confirmation & Outcome Shortcut */}
              {result.patient_id && (
                <div style={{
                  background: 'var(--success-tint)',
                  border: '1px solid var(--success-border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '12px 14px',
                  marginBottom: 16,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: 8
                }}>
                  <div style={{display:'flex',alignItems:'center',gap:8}}>
                    <Icon name="checkCircle" size={16} color="var(--success)" />
                    <div>
                      <div style={{fontSize:12.5,fontWeight:600,color:'var(--success)'}}>
                        Saved to Clinical Registry
                      </div>
                      <div style={{fontSize:11,color:'var(--text-muted)'}}>
                        ID: <span className="font-mono" style={{fontWeight:600,color:'var(--text-primary)'}}>#{result.patient_id.slice(0, 8)}</span> · Model: {result.model_version || 'v1'}
                      </div>
                    </div>
                  </div>
                  <div style={{display:'flex',gap:6}}>
                    <button
                      className="btn btn-primary btn-sm"
                      style={{fontSize:11,padding:'4px 9px'}}
                      onClick={() => {
                        if (onOpenOutcomeModal) {
                          onOpenOutcomeModal({
                            id: result.patient_id,
                            hba1c_v1: form.hba1c_v1,
                            age: form.age,
                            gender: form.gender,
                            prediction: result
                          });
                        } else if (onGoOutcomes) {
                          onGoOutcomes();
                        }
                      }}
                    >
                      <Icon name="clipboard" size={12} /> Record Outcome
                    </button>
                    {onGoOutcomes && (
                      <button
                        className="btn btn-secondary btn-sm"
                        style={{fontSize:11,padding:'4px 9px'}}
                        onClick={onGoOutcomes}
                      >
                        Pending List
                      </button>
                    )}
                  </div>
                </div>
              )}

              {result.persistence_warning && (
                <div style={{
                  background: 'var(--warning-tint)',
                  border: '1px solid var(--warning-border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '8px 12px',
                  marginBottom: 14,
                  fontSize: 12,
                  color: 'var(--warning)'
                }}>
                  ⚠️ {result.persistence_warning}
                </div>
              )}

              {/* Gauge Meter */}
              <div style={{textAlign:'center',padding:'10px 0'}}>
                <div className="gauge-container">
                  <svg className="gauge-svg" viewBox="0 0 120 120">
                    <circle className="gauge-bg" cx="60" cy="60" r="50" />
                    <circle
                      className="gauge-bar"
                      cx="60" cy="60" r="50"
                      stroke={result.effective ? 'var(--success)' : 'var(--warning)'}
                      strokeDasharray="314.159"
                      strokeDashoffset={314.159 - (314.159 * result.prob_effective) / 100}
                    />
                  </svg>
                  <div className="gauge-center">
                    <div className="gauge-val" style={{color: result.effective ? 'var(--success)' : 'var(--warning)'}}>
                      {result.prob_effective}%
                    </div>
                    <div className="gauge-sub">Effectiveness</div>
                  </div>
                </div>

                <div style={{fontSize:18,fontWeight:700,marginTop:12,color: result.effective ? 'var(--success)' : 'var(--warning)'}}>
                  {result.effective ? 'Treatment Likely Effective' : 'Treatment May Be Ineffective'}
                </div>
                <div style={{fontSize:13,color:'var(--text-secondary)',marginTop:4,maxWidth:340,margin:'4px auto 0'}}>
                  Calibrated model estimate based on baseline clinical profile.
                  {!result.effective && form.adherence === 0 && (
                    <span style={{display:'block',marginTop:6,fontSize:12,color:'var(--primary)',fontWeight:500}}>
                      💡 Note: Low adherence & lifestyle compliance are major dampening factors for this score.
                    </span>
                  )}
                </div>
              </div>

              {/* Dual Probability Bar */}
              <div style={{marginTop:18,paddingTop:14,borderTop:'1px solid var(--border-default)'}}>
                <div style={{display:'flex',justifyContent:'space-between',fontSize:12,marginBottom:6}}>
                  <span style={{color:'var(--success)',fontWeight:600}}>Likely Effective: {result.prob_effective}%</span>
                  <span style={{color:'var(--danger)',fontWeight:600}}>Not Effective: {result.prob_not_effective}%</span>
                </div>
                <div style={{height:8,borderRadius:10,background:'var(--bg-muted)',display:'flex',overflow:'hidden'}}>
                  <div style={{width:`${result.prob_effective}%`,background:'var(--success)'}} />
                  <div style={{width:`${result.prob_not_effective}%`,background:'var(--danger)'}} />
                </div>
              </div>

              {/* Cluster Phenotype Assignment Card */}
              <div style={{
                marginTop:18, background:'var(--bg-muted)', borderRadius:'var(--radius-sm)',
                padding:14, border:'1px solid var(--border-default)'
              }}>
                <div style={{display:'flex',alignItems:'center',justifyContent:'space-between',marginBottom:8}}>
                  <span style={{fontSize:12,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)'}}>
                    Cluster Phenotype Assignment
                  </span>
                  <span className="badge badge-neutral font-mono">Cluster C{result.cluster}</span>
                </div>
                <div style={{display:'grid',gridTemplateColumns:'repeat(2, 1fr)',gap:10,fontSize:12}}>
                  <div>
                    <span style={{color:'var(--text-muted)'}}>Group Size: </span>
                    <strong className="font-mono">{result.cluster_info?.size} patients</strong>
                  </div>
                  <div>
                    <span style={{color:'var(--text-muted)'}}>Mean HbA1c: </span>
                    <strong className="font-mono">{result.cluster_info?.mean_hba1c}%</strong>
                  </div>
                  <div>
                    <span style={{color:'var(--text-muted)'}}>Mean BMI: </span>
                    <strong className="font-mono">{result.cluster_info?.mean_bmi}</strong>
                  </div>
                  <div>
                    <span style={{color:'var(--text-muted)'}}>Cohort Success: </span>
                    <strong className="font-mono">{Math.round((result.cluster_info?.effectiveness_rate || 0)*100)}%</strong>
                  </div>
                </div>
              </div>

              {/* Clinical Quick Navigation Actions */}
              <div style={{display:'flex',gap:10,marginTop:18}}>
                <button
                  className="btn btn-secondary btn-sm"
                  style={{flex:1}}
                  onClick={onOpenWhatIf}
                >
                  <Icon name="zap" size={14} color="var(--primary)" /> Test What-If Scenarios
                </button>
                <button
                  className="btn btn-secondary btn-sm"
                  style={{flex:1}}
                  onClick={onOpenAssessment}
                >
                  <Icon name="stethoscope" size={14} color="#0ea5e9" /> Full Assessment
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* ── PASTE & PARSE MODAL DIALOG ── */}
      {showPasteModal && (
        <div className="modal-overlay" onClick={() => setShowPasteModal(false)}>
          <div className="modal-dialog" onClick={e => e.stopPropagation()}>
            <div style={{padding:'18px 22px',borderBottom:'1px solid var(--border-default)',display:'flex',justifyContent:'space-between',alignItems:'center'}}>
              <div style={{fontSize:16,fontWeight:700}}>Paste Clinical Note or Snippet</div>
              <button onClick={() => setShowPasteModal(false)}>
                <Icon name="x" size={18} />
              </button>
            </div>

            <div style={{padding:'20px 22px'}}>
              <p style={{fontSize:13,color:'var(--text-muted)',marginBottom:10}}>
                Paste a physician note, EHR snippet, or CSV summary. The system automatically extracts age, sex, BMI, labs, and medications.
              </p>
              <textarea
                rows="4"
                className="input-text"
                placeholder='e.g., "57yo male with BMI 26.5, HbA1c 7.4, fasting glucose 195, BP 132 on metformin. Poor compliance."'
                value={pasteSnippet}
                onChange={e => setPasteSnippet(e.target.value)}
                style={{resize:'vertical',fontFamily:'var(--font-sans)',marginBottom:14}}
              />

              <div style={{display:'flex',gap:10}}>
                <button className="btn btn-secondary btn-sm" onClick={handleParseSnippet}>
                  Extract Fields
                </button>
                {pastePreview && (
                  <button className="btn btn-primary btn-sm" onClick={applyParsedSnippet}>
                    Apply Extracted Values to Intake
                  </button>
                )}
              </div>

              {pastePreview && (
                <div style={{marginTop:16,background:'var(--bg-muted)',borderRadius:'var(--radius-sm)',padding:12}}>
                  <div style={{fontSize:12,fontWeight:600,color:'var(--text-secondary)',marginBottom:6}}>
                    Preview Extracted Entities:
                  </div>
                  <div style={{display:'flex',flexWrap:'wrap',gap:6}}>
                    {Object.entries(pastePreview).map(([k, v]) => (
                      <span key={k} className="badge badge-success font-mono">
                        {k}: {v}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── WHAT-IF ANALYSIS COMPONENT (Fixed Chart, Delta Chips, Clean Banner) ────
function CounterfactualView({ patient, onGoPredict, showToast }) {
  const [form, setForm] = useState(patient);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const chartRef = useRef(null);
  const chartInst = useRef(null);

  useEffect(() => setForm(patient), [patient]);

  const runAnalysis = async () => {
    if (!form) return;
    setLoading(true);
    setError('');
    try {
      const res = await apiRequest('/counterfactual', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form)
      });
      setResult(res);
      showToast('What-If counterfactual scenarios computed', 'success');
    } catch (err) {
      setError(err.message);
      showToast(err.message, 'danger');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (form && !result) runAnalysis();
  }, [form]);

  // Render scenario comparison chart with fixed dimensions
  useEffect(() => {
    if (!result || !chartRef.current) return;
    if (chartInst.current) chartInst.current.destroy();

    const labels = ['Original Baseline', 'Scenario 1: Lifestyle', 'Scenario 2: Regimen', 'Scenario 3: Combination'];
    const dataVals = [result.original.prob_effective, ...result.scenarios.map(s => s.prediction.prob_effective)];
    const bgColors = ['#94a3b8', '#0ea5e9', '#f59e0b', '#10b981'];

    chartInst.current = new Chart(chartRef.current, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          data: dataVals,
          backgroundColor: bgColors,
          borderRadius: 6,
          barPercentage: 0.55
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: { label: ctx => `Probability: ${ctx.raw}%` }
          }
        },
        scales: {
          y: {
            min: 0, max: 100,
            ticks: { callback: v => `${v}%`, font: { family: 'Inter', size: 11 } },
            grid: { color: 'rgba(150,150,150,0.1)' }
          },
          x: {
            ticks: { font: { family: 'Inter', size: 12, weight: '500' } },
            grid: { display: false }
          }
        }
      }
    });

    return () => chartInst.current?.destroy();
  }, [result]);

  if (!form) {
    return (
      <div className="card" style={{textAlign:'center',padding:40}}>
        <h3>No Active Patient Profile</h3>
        <p style={{color:'var(--text-muted)',margin:'8px 0 16px'}}>Please enter or select a patient in the Predict tab first.</p>
        <button className="btn btn-primary" onClick={onGoPredict}>Go to Predict Intake</button>
      </div>
    );
  }

  return (
    <div>
      <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:20}}>
        <div>
          <h1 style={{fontSize:22,fontWeight:700}}>Counterfactual What-If Analysis</h1>
          <p style={{fontSize:13,color:'var(--text-muted)'}}>
            Simulate localized covariate modifications to evaluate estimated probability shifts.
          </p>
        </div>
        <button className="btn btn-primary btn-sm" onClick={runAnalysis} disabled={loading}>
          <Icon name="refreshCw" size={14} /> {loading ? 'Re-computing…' : 'Re-run Scenarios'}
        </button>
      </div>

      {/* Single Consolidated Clinical Notice Banner */}
      <div style={{
        background:'var(--info-tint)', border:'1px solid var(--info-border)',
        borderRadius:'var(--radius-md)', padding:'12px 16px', marginBottom:20,
        display:'flex', alignItems:'center', gap:12
      }}>
        <Icon name="info" size={18} color="var(--info)" />
        <span style={{fontSize:13,color:'var(--text-secondary)'}}>
          <strong>Investigational Notice:</strong> Counterfactual adjustments represent predictive what-if comparisons from observational training distributions. They do not constitute dosing protocols or causal treatment guarantees.
        </span>
      </div>

      {result && (
        <div>
          {/* Baseline vs Scenarios Cards Grid */}
          <div className="grid-3" style={{marginBottom:24}}>
            {result.scenarios.map((sc, idx) => {
              const delta = sc.prediction.prob_effective - result.original.prob_effective;
              const isPositive = delta > 0;
              return (
                <div key={idx} className="card" style={{position:'relative'}}>
                  <div style={{display:'flex',justifyContent:'space-between',alignItems:'flex-start',marginBottom:10}}>
                    <span className="badge badge-neutral">Scenario {idx + 1}</span>
                    <span className={`badge ${isPositive ? 'badge-success' : 'badge-neutral'} font-mono`}>
                      {isPositive ? `+${delta.toFixed(1)} pp` : `${delta.toFixed(1)} pp`}
                    </span>
                  </div>

                  <div style={{fontSize:15,fontWeight:700,marginBottom:4}}>{sc.name}</div>
                  <div style={{fontSize:12,color:'var(--text-muted)',marginBottom:14,minHeight:36}}>
                    {sc.description}
                  </div>

                  {/* Before / After Probability Strip */}
                  <div style={{
                    display:'flex', alignItems:'center', justifyContent:'space-between',
                    padding:'12px 14px', borderRadius:'var(--radius-sm)', background:'var(--bg-muted)',
                    marginBottom:14
                  }}>
                    <div>
                      <div style={{fontSize:10,textTransform:'uppercase',color:'var(--text-muted)',fontWeight:700}}>Baseline</div>
                      <div className="font-mono" style={{fontSize:16,fontWeight:600}}>{result.original.prob_effective}%</div>
                    </div>
                    <Icon name="arrowRight" size={16} color="var(--text-muted)" />
                    <div>
                      <div style={{fontSize:10,textTransform:'uppercase',color:'var(--text-muted)',fontWeight:700}}>After Change</div>
                      <div className="font-mono" style={{fontSize:18,fontWeight:700,color: isPositive ? 'var(--success)' : 'var(--text-primary)'}}>
                        {sc.prediction.prob_effective}%
                      </div>
                    </div>
                  </div>

                  <div style={{display:'flex',flexWrap:'wrap',gap:5}}>
                    {Object.entries(sc.changes).map(([k, v]) => (
                      <span key={k} className="badge badge-neutral font-mono" style={{fontSize:11}}>
                        {k}: {v}
                      </span>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Comparison Bar Chart (Fixed Height 260px) */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <div className="card-title">Scenario Effectiveness Comparison</div>
                <div className="card-subtitle">Probability of reaching target glycaemic status across modifications</div>
              </div>
              <span className="badge badge-success">Best: {result.best_scenario}</span>
            </div>
            <div style={{height:260,width:'100%',position:'relative'}}>
              <canvas ref={chartRef}></canvas>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── CAUSAL ANALYSIS COMPONENT (Forest Plot & Resolved CI Discrepancy) ───────
function CausalView({ patient, onGoPredict, showToast }) {
  const [form, setForm] = useState(patient);
  const [selectedDrug, setSelectedDrug] = useState('metformin');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => setForm(patient), [patient]);

  const runCausal = async (drug = selectedDrug) => {
    if (!form) return;
    setLoading(true);
    setError('');
    try {
      const [ate, cate] = await Promise.all([
        apiRequest('/causal/ate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ treatment: drug })
        }),
        apiRequest('/causal/cate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...form, treatment: drug })
        })
      ]);
      setResult({ ate, cate });
      showToast(`Causal effect estimates computed for ${drug}`, 'success');
    } catch (err) {
      setError(err.message);
      showToast(err.message, 'danger');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (form) runCausal(selectedDrug);
  }, [form, selectedDrug]);

  if (!form) {
    return (
      <div className="card" style={{textAlign:'center',padding:40}}>
        <h3>No Active Patient Profile</h3>
        <p style={{color:'var(--text-muted)',margin:'8px 0 16px'}}>Please enter a patient in Predict first.</p>
        <button className="btn btn-primary" onClick={onGoPredict}>Go to Predict Intake</button>
      </div>
    );
  }

  const DRUGS_LIST = [
    { id: 'metformin', label: 'Metformin', class: 'Biguanide' },
    { id: 'sulfonylurea', label: 'Sulfonylurea', class: 'Secretagogue' },
    { id: 'dpp4', label: 'DPP-4 Inhibitor', class: 'Incretin Enhancer' },
    { id: 'sglt2', label: 'SGLT-2 Inhibitor', class: 'Glucuretic' },
    { id: 'insulin', label: 'Basal Insulin', class: 'Injectable' }
  ];

  return (
    <div>
      <div style={{marginBottom:20}}>
        <h1 style={{fontSize:22,fontWeight:700}}>Causal Treatment Effect Estimation</h1>
        <p style={{fontSize:13,color:'var(--text-muted)'}}>
          Doubly robust cross-fitted AIPW + EconML X-Learner conditional add-on effects (CATE) controlling for baseline confounding.
        </p>
      </div>

      {/* Drug Selection Chips */}
      <div style={{display:'flex',gap:10,marginBottom:20,flexWrap:'wrap'}}>
        {DRUGS_LIST.map(d => (
          <button
            key={d.id}
            onClick={() => setSelectedDrug(d.id)}
            style={{
              padding:'8px 16px', borderRadius:'var(--radius-sm)',
              border: selectedDrug === d.id ? '1.5px solid var(--primary)' : '1px solid var(--border-default)',
              background: selectedDrug === d.id ? 'var(--primary-tint)' : 'var(--bg-card)',
              color: selectedDrug === d.id ? 'var(--primary)' : 'var(--text-primary)',
              fontWeight: 600, fontSize: 13, display:'flex', alignItems:'center', gap:8
            }}
          >
            <Icon name="pill" size={16} />
            <span>{d.label}</span>
          </button>
        ))}
      </div>

      {result && (
        <div style={{display:'flex',flexDirection:'column',gap:20}}>
          {/* Main Causal Result Card with Forest Plot Representation */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <div className="card-title">
                  Conditional Average Treatment Effect (CATE) — {selectedDrug.toUpperCase()}
                </div>
                <div className="card-subtitle">Estimated add-on effect for this patient profile versus baseline</div>
              </div>
              <span className={`badge ${result.cate.positivity_flag ? 'badge-success' : 'badge-warning'}`}>
                {result.cate.positivity_flag ? 'Within Empirical Support Region' : 'Positivity Warning'}
              </span>
            </div>

            <div className="grid-2" style={{alignItems:'center'}}>
              <div style={{textAlign:'center',padding:'16px 0'}}>
                <div className="font-mono" style={{fontSize:42,fontWeight:700,color: result.cate.patient_cate >= 0 ? 'var(--success)' : 'var(--warning)'}}>
                  {result.cate.patient_cate >= 0 ? '+' : ''}{(result.cate.patient_cate * 100).toFixed(1)} pp
                </div>
                <div style={{fontSize:13,fontWeight:600,color:'var(--text-primary)',marginTop:4}}>
                  Individual Patient CATE Point Estimate
                </div>
                <div style={{fontSize:12,color:'var(--text-muted)',marginTop:2}}>
                  EconML X-Learner conditional response function
                </div>
              </div>

              {/* Resolved Forest-Plot Style Whisker for Population ATE */}
              <div style={{background:'var(--bg-muted)',borderRadius:'var(--radius-md)',padding:18}}>
                <div style={{fontSize:12,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)',marginBottom:10}}>
                  Population Benchmark (AIPW ATE & 95% Confidence Interval)
                </div>
                <div style={{display:'flex',justifyContent:'space-between',fontSize:13,marginBottom:6}}>
                  <span>Population Average Effect:</span>
                  <strong className="font-mono">{(result.ate.ate_estimate * 100).toFixed(1)} pp</strong>
                </div>
                <div style={{display:'flex',justifyContent:'space-between',fontSize:13,marginBottom:12}}>
                  <span>95% Population CI:</span>
                  <strong className="font-mono">
                    [{(result.ate.ci_lower * 100).toFixed(1)} pp, {(result.ate.ci_upper * 100).toFixed(1)} pp]
                  </strong>
                </div>

                {/* Number Line Visual */}
                <div style={{position:'relative',height:24,background:'var(--bg-surface)',borderRadius:6,border:'1px solid var(--border-default)',display:'flex',alignItems:'center'}}>
                  {/* CI Whisker bar */}
                  <div style={{
                    position:'absolute',
                    left:`${Math.max(0, Math.min(100, result.ate.ci_lower * 200))}%`,
                    width:`${Math.max(2, Math.min(100, (result.ate.ci_upper - result.ate.ci_lower) * 200))}%`,
                    height:6, background:'#38bdf8', borderRadius:3
                  }} />
                  {/* Patient CATE dot */}
                  <div style={{
                    position:'absolute',
                    left:`${Math.max(0, Math.min(96, result.cate.patient_cate * 200))}%`,
                    width:12, height:12, borderRadius:'50%', background:'var(--primary)',
                    transform:'translateX(-6px)', border:'2px solid white', boxShadow:'0 0 4px rgba(0,0,0,0.3)'
                  }} title={`Patient CATE: ${(result.cate.patient_cate*100).toFixed(1)} pp`} />
                </div>
                <div style={{fontSize:11,color:'var(--text-muted)',marginTop:6,display:'flex',justifyContent:'space-between'}}>
                  <span>0 pp</span>
                  <span style={{color:'var(--primary)',fontWeight:600}}>▲ Orange = Patient CATE</span>
                  <span>+50 pp</span>
                </div>
              </div>
            </div>
          </div>

          {/* Clinical Interpretation Cards */}
          <div className="grid-2">
            <div className="card">
              <div style={{fontWeight:700,fontSize:14,marginBottom:6,display:'flex',alignItems:'center',gap:6,color:'var(--success)'}}>
                <Icon name="check" size={16} /> Clinical Significance
              </div>
              <p style={{fontSize:13,lineHeight:1.6,color:'var(--text-secondary)'}}>
                Adjusting for baseline glycaemic markers and other concurrent medications, the conditional model estimates that adding {selectedDrug} shifts this patient’s likelihood of achieving target control by {(result.cate.patient_cate * 100).toFixed(1)} percentage points.
              </p>
            </div>
            <div className="card">
              <div style={{fontWeight:700,fontSize:14,marginBottom:6,display:'flex',alignItems:'center',gap:6,color:'var(--warning)'}}>
                <Icon name="alertTriangle" size={16} /> Methodological Boundaries
              </div>
              <p style={{fontSize:13,lineHeight:1.6,color:'var(--text-secondary)'}}>
                This is a counterfactual estimation derived from baseline observational data. It does not replace individualized clinical judgment, contraindication verification, or tolerability screening.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── PATIENT ASSESSMENT & CLINICAL SYNTHESIS COMPONENT ──────────────────────
function AssessmentView({ patient, onGoPredict, showToast }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [aiRecs, setAiRecs] = useState(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState('');

  useEffect(() => {
    if (!patient) return;
    setAiRecs(null);
    setAiError('');
    setLoading(true);
    Promise.all([
      apiRequest('/predict?persist=false', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patient) }),
      apiRequest('/explain', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patient) })
    ])
      .then(([pred, expl]) => {
        setData({ prediction: pred, explanation: expl });
        setLoading(false);
      })
      .catch(err => {
        showToast(err.message, 'danger');
        setLoading(false);
      });
  }, [patient]);

  const generateAi = async () => {
    if (!patient || aiLoading) return;
    setAiLoading(true);
    setAiError('');
    try {
      const res = await apiRequest('/recommendations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patient),
        timeout: 45000
      });
      setAiRecs(res.recommendations);
      showToast('AI-assisted decision support synthesized', 'success');
    } catch (err) {
      setAiError(err.message || 'Unable to generate AI-assisted decision support.');
      showToast(err.message, 'danger');
    } finally {
      setAiLoading(false);
    }
  };

  if (!patient) {
    return (
      <div className="card" style={{textAlign:'center',padding:40}}>
        <h3>No Active Patient Profile</h3>
        <p style={{color:'var(--text-muted)',margin:'8px 0 16px'}}>Please enter a patient in Predict first.</p>
        <button className="btn btn-primary" onClick={onGoPredict}>Go to Predict Intake</button>
      </div>
    );
  }

  if (loading || !data) {
    return (
      <div className="card" style={{padding:32}}>
        <div className="skeleton" style={{height:30,width:'40%',marginBottom:16}} />
        <div className="skeleton" style={{height:18,width:'80%',marginBottom:24}} />
        <div className="grid-3">
          <div className="skeleton" style={{height:120}} />
          <div className="skeleton" style={{height:120}} />
          <div className="skeleton" style={{height:120}} />
        </div>
      </div>
    );
  }

  const p = data.prediction;
  const expl = data.explanation;

  return (
    <div>
      <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:20}}>
        <div>
          <h1 style={{fontSize:22,fontWeight:700}}>Integrated Patient Clinical Assessment</h1>
          <p style={{fontSize:13,color:'var(--text-muted)'}}>
            Multi-modal synthesis of predictive confidence, SHAP attribution drivers, and stratified phenotype evidence.
          </p>
        </div>
        <div style={{display:'flex',gap:10}}>
          <button className="btn btn-secondary btn-sm" onClick={() => window.print()}>
            <Icon name="printer" size={14} /> Print Report
          </button>
        </div>
      </div>

      {/* 3-Column Clinical Synthesis Evidence Row */}
      <div className="grid-3" style={{marginBottom:24}}>
        <div className="card">
          <div style={{fontSize:11,fontWeight:700,color:'var(--text-muted)',textTransform:'uppercase',marginBottom:6}}>
            1. Predictive Stance
          </div>
          <div style={{fontSize:18,fontWeight:700,color: p.effective ? 'var(--success)' : 'var(--warning)',marginBottom:6}}>
            {p.effective ? 'Likely Effective' : 'May Be Ineffective'} ({p.prob_effective}%)
          </div>
          <p style={{fontSize:12.5,color:'var(--text-secondary)',lineHeight:1.5}}>
            Model probability of achieving Visit 3 target glycemic control based on 14 baseline covariates.
          </p>
        </div>

        <div className="card">
          <div style={{fontSize:11,fontWeight:700,color:'var(--text-muted)',textTransform:'uppercase',marginBottom:6}}>
            2. Phenotype Cohort
          </div>
          <div style={{fontSize:18,fontWeight:700,color:'var(--primary)',marginBottom:6}}>
            Cluster Phenotype C{p.cluster}
          </div>
          <p style={{fontSize:12.5,color:'var(--text-secondary)',lineHeight:1.5}}>
            Cohort of {p.cluster_info?.size} patients exhibiting {Math.round((p.cluster_info?.effectiveness_rate || 0)*100)}% historical response rate.
          </p>
        </div>

        <div className="card">
          <div style={{fontSize:11,fontWeight:700,color:'var(--text-muted)',textTransform:'uppercase',marginBottom:6}}>
            3. Key Modifiable Driver
          </div>
          <div style={{fontSize:18,fontWeight:700,color:'#0ea5e9',marginBottom:6}}>
            Adherence & Lifestyle
          </div>
          <p style={{fontSize:12.5,color:'var(--text-secondary)',lineHeight:1.5}}>
            Non-adherence exerts strong negative SHAP influence on model confidence.
          </p>
        </div>
      </div>

      {/* Diverging SHAP Feature Attributions Bar Chart */}
      <div className="card" style={{marginBottom:24}}>
        <div className="card-header">
          <div className="card-title-group">
            <div className="card-title">SHAP Predictive Feature Contributions</div>
            <div className="card-subtitle">Quantified impact of baseline values pushing prediction towards Effective (+) or Not Effective (−)</div>
          </div>
        </div>

        <div style={{display:'flex',flexDirection:'column',gap:10}}>
          {expl.feature_contributions.slice(0, 6).map((item, idx) => {
            const isPos = item.shap_value >= 0;
            const barW = Math.min(100, Math.abs(item.shap_value) * 600);
            return (
              <div key={idx} style={{display:'grid',gridTemplateColumns:'160px 1fr 80px',alignItems:'center',gap:16}}>
                <div style={{fontSize:13,fontWeight:600,color:'var(--text-primary)'}}>{item.feature}</div>
                <div style={{height:18,background:'var(--bg-muted)',borderRadius:4,position:'relative',overflow:'hidden'}}>
                  <div style={{
                    position:'absolute',
                    top:0, bottom:0,
                    left: isPos ? '50%' : `calc(50% - ${barW/2}%)`,
                    width: `${barW/2}%`,
                    background: isPos ? 'var(--success)' : 'var(--danger)',
                    borderRadius: 3
                  }} />
                  <div style={{position:'absolute',left:'50%',top:0,bottom:0,width:1,background:'var(--border-strong)'}} />
                </div>
                <div className="font-mono" style={{fontSize:12,fontWeight:600,textAlign:'right',color: isPos ? 'var(--success)' : 'var(--danger)'}}>
                  {isPos ? `+${item.shap_value.toFixed(3)}` : item.shap_value.toFixed(3)}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* AI Decision Support Items */}
      <div className="card">
        <div className="card-header">
          <div className="card-title-group">
            <div className="card-title">AI-Assisted Decision Support Interpretations</div>
            <div className="card-subtitle">Synthesized from predictive, SHAP, and causal parameters. Non-prescriptive clinical review items.</div>
          </div>
          {!aiRecs && (
            <button className="btn btn-primary btn-sm" onClick={generateAi} disabled={aiLoading}>
              <Icon name="sparkles" size={14} /> {aiLoading ? 'Synthesizing…' : (aiError ? 'Retry Generation' : 'Generate Decision Support')}
            </button>
          )}
        </div>

        {aiError && (
          <div style={{padding:'12px 14px',borderRadius:'var(--radius-sm)',background:'var(--danger-tint)',border:'1px solid var(--danger-border)',color:'var(--danger)',fontSize:13,marginBottom:12}}>
            <strong>Synthesis failed:</strong> {aiError}
          </div>
        )}

        {aiLoading && !aiRecs && (
          <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit, minmax(260px, 1fr))',gap:12}}>
            <div className="skeleton" style={{height:110}} />
            <div className="skeleton" style={{height:110}} />
            <div className="skeleton" style={{height:110}} />
          </div>
        )}

        {aiRecs && (
          <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit, minmax(320px, 1fr))',gap:16}}>
            {aiRecs.map((rec, i) => (
              <div key={i} style={{background:'var(--bg-muted)',borderRadius:'var(--radius-sm)',padding:16,border:'1px solid var(--border-default)'}}>
                <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:8}}>
                  <span style={{fontSize:13,fontWeight:700}}>{rec.title}</span>
                  <span className="badge badge-neutral">{rec.evidence_type}</span>
                </div>
                <p style={{fontSize:13,lineHeight:1.55,color:'var(--text-secondary)',marginBottom:10}}>{rec.recommendation}</p>
                <details style={{fontSize:11.5,color:'var(--text-muted)'}}>
                  <summary style={{cursor:'pointer',fontWeight:600}}>View supporting evidence</summary>
                  <div style={{marginTop:6,padding:8,background:'var(--bg-surface)',borderRadius:4}}>
                    {rec.evidence}
                  </div>
                </details>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

// ── OUTCOME CAPTURE MODAL (Inline & Dialog Ground Truth Entry) ─────────────
function OutcomeModal({ patient, onClose, onSuccess, showToast, user }) {
  const [outcomeLabel, setOutcomeLabel] = useState(0); // Primary: 0 = Effective, 1 = Not Effective
  const [followupTimepoint, setFollowupTimepoint] = useState('v2'); // 'v2' = 3-month follow-up, 'v3' = 6-month endpoint
  const [followupA1c, setFollowupA1c] = useState('');
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const baselineA1c = patient?.hba1c_v1 || 0;
  const a1cNum = parseFloat(followupA1c);
  const isValidA1c = !isNaN(a1cNum) && a1cNum >= 3.0 && a1cNum <= 25.0;

  // Auto-calculated rule comparison for clinical reference
  const ruleComparison = useMemo(() => {
    if (!isValidA1c) return null;
    const drop = baselineA1c - a1cNum;
    const ruleSaysEffective = (a1cNum <= 7.0 || drop >= 0.5);
    return {
      ruleLabel: ruleSaysEffective ? 0 : 1,
      ruleText: ruleSaysEffective ? 'Effective (0)' : 'Not Effective (1)',
      drop: drop.toFixed(1)
    };
  }, [isValidA1c, baselineA1c, a1cNum]);

  const handleSubmit = async (e) => {
    e?.preventDefault();
    setSubmitting(true);
    try {
      const payload = {
        outcome_label: outcomeLabel,
        followup_hba1c: isValidA1c ? a1cNum : null,
        followup_timepoint: followupTimepoint,
        notes: notes || undefined,
        recorded_by: user?.name || "Dr. Sharma"
      };
      const res = await apiRequest(`/patients/${patient.id}/outcome`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      showToast(`Outcome recorded: ${res.outcome_text} (${res.new_labeled_since_retrain}/${res.retrain_threshold} labeled for next retrain)`, 'success');
      if (res.retrain_triggered) {
        showToast('🎯 Retrain threshold reached! Background retraining triggered.', 'info');
      }
      onSuccess(res);
      onClose();
    } catch (err) {
      showToast(err.message || 'Failed to record outcome', 'danger');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-dialog" onClick={e => e.stopPropagation()} style={{maxWidth:540}}>
        <div style={{padding:'16px 20px',borderBottom:'1px solid var(--border-default)',display:'flex',justifyContent:'space-between',alignItems:'center'}}>
          <div style={{display:'flex',alignItems:'center',gap:8}}>
            <Icon name="clipboard" size={18} color="var(--primary)" />
            <span style={{fontSize:16,fontWeight:700}}>Record Verified Clinical Outcome</span>
          </div>
          <button className="icon-btn" onClick={onClose}><Icon name="x" size={16} /></button>
        </div>

        <div style={{padding:'20px'}}>
          {/* Patient Baseline Context */}
          <div style={{background:'var(--bg-muted)',borderRadius:'var(--radius-sm)',padding:'12px 14px',marginBottom:16,fontSize:12.5}}>
            <div style={{display:'flex',justifyContent:'space-between',marginBottom:6}}>
              <span style={{color:'var(--text-muted)'}}>Patient ID: <strong className="font-mono" style={{color:'var(--text-primary)'}}>#{patient.id?.slice(0, 8)}</strong></span>
              <span>Baseline HbA1c: <strong className="font-mono">{baselineA1c}%</strong></span>
            </div>
            {patient.prediction && (
              <div style={{fontSize:11.5,color:'var(--text-secondary)'}}>
                Intake Predicted: <strong>{patient.prediction.prob_effective}% Effective</strong> ({patient.prediction.label === 0 ? 'Likely Effective' : 'May Be Ineffective'})
              </div>
            )}
          </div>

          <form onSubmit={handleSubmit}>
            {/* Primary Clinician Designation */}
            <div className="field">
              <label className="field-label" style={{fontWeight:600}}>
                <span>Primary Clinical Outcome Designation *</span>
              </label>
              <div className="segmented-control" style={{width:'100%'}}>
                <button
                  type="button"
                  className={`segmented-btn ${outcomeLabel === 0 ? 'active' : ''}`}
                  style={{flex:1, color: outcomeLabel === 0 ? 'var(--success)' : undefined}}
                  onClick={() => setOutcomeLabel(0)}
                >
                  <Icon name="checkCircle" size={14} style={{marginRight:4}} /> Effective (0)
                </button>
                <button
                  type="button"
                  className={`segmented-btn ${outcomeLabel === 1 ? 'active' : ''}`}
                  style={{flex:1, color: outcomeLabel === 1 ? 'var(--danger)' : undefined}}
                  onClick={() => setOutcomeLabel(1)}
                >
                  <Icon name="alertTriangle" size={14} style={{marginRight:4}} /> Not Effective (1)
                </button>
              </div>
              <div className="field-hint" style={{marginTop:4,fontSize:11.5}}>
                Direct clinician judgment is the primary source of truth for CDSS continuous learning.
              </div>
            </div>

            {/* Visit / Time-point */}
            <div className="field">
              <label className="field-label">Follow-up Timepoint</label>
              <div className="segmented-control" style={{width:'100%'}}>
                <button
                  type="button"
                  className={`segmented-btn ${followupTimepoint === 'v2' ? 'active' : ''}`}
                  style={{flex:1}}
                  onClick={() => setFollowupTimepoint('v2')}
                >
                  Visit 2 (3-Month Follow-up)
                </button>
                <button
                  type="button"
                  className={`segmented-btn ${followupTimepoint === 'v3' ? 'active' : ''}`}
                  style={{flex:1}}
                  onClick={() => setFollowupTimepoint('v3')}
                >
                  Visit 3 (6-Month Endpoint)
                </button>
              </div>
            </div>

            {/* Supporting HbA1c */}
            <div className="field">
              <label className="field-label">
                <span>Supporting Follow-up HbA1c (%) (Optional)</span>
                <span className="field-hint">Range: 3.0 – 25.0%</span>
              </label>
              <div className="input-wrap">
                <input
                  type="number"
                  step="0.1"
                  min="3.0"
                  max="25.0"
                  placeholder="e.g. 6.8"
                  className="input-text font-mono"
                  value={followupA1c}
                  onChange={e => setFollowupA1c(e.target.value)}
                />
                <span className="input-suffix">%</span>
              </div>
            </div>

            {/* Supporting Rule Comparison note */}
            {ruleComparison && (
              <div style={{
                background: 'var(--bg-muted)',
                border: '1px solid var(--border-default)',
                borderRadius:'var(--radius-sm)',
                padding:'10px 12px',
                marginBottom:14,
                fontSize:12
              }}>
                <div style={{color:'var(--text-secondary)'}}>
                  Rule reference (Δ {ruleComparison.drop}%): rule suggests <strong>{ruleComparison.ruleText}</strong>.
                  {ruleComparison.ruleLabel !== outcomeLabel && (
                    <span style={{color:'var(--warning)',marginLeft:4}}>
                      (Clinician decision overrides heuristic).
                    </span>
                  )}
                </div>
              </div>
            )}

            {/* Notes */}
            <div className="field">
              <label className="field-label">Clinical Notes / Rationale (Optional)</label>
              <textarea
                rows="2"
                className="input-text"
                placeholder="e.g. Good glycaemic control achieved, patient compliant with regimen..."
                value={notes}
                onChange={e => setNotes(e.target.value)}
              />
            </div>

            <div style={{display:'flex',justifyContent:'flex-end',gap:10,marginTop:20}}>
              <button type="button" className="btn btn-secondary" onClick={onClose} disabled={submitting}>
                Cancel
              </button>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={submitting}
              >
                {submitting ? 'Saving...' : 'Confirm & Save Outcome'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}

// ── PENDING OUTCOMES & CLINICAL REGISTRY VIEW ──────────────────────────────
function PendingOutcomesView({ stats, onStatsUpdate, showToast, onSelectPatient, user }) {
  const [tab, setTab] = useState('pending_outcome'); // 'pending_outcome' | 'labeled' | 'all'
  const [sourceFilter, setSourceFilter] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [patients, setPatients] = useState([]);
  const [totalCount, setTotalCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const [activeOutcomePatient, setActiveOutcomePatient] = useState(null);

  const fetchPatients = useCallback(() => {
    setLoading(true);
    apiRequest(`/patients?status=${tab}&source=${sourceFilter}&limit=100`)
      .then(res => {
        setPatients(res.patients || []);
        setTotalCount(res.total || 0);
        setLoading(false);
      })
      .catch(err => {
        showToast(err.message, 'danger');
        setLoading(false);
      });
  }, [tab, sourceFilter, showToast]);

  useEffect(() => {
    fetchPatients();
  }, [fetchPatients]);

  const filteredPatients = useMemo(() => {
    if (!searchQuery.trim()) return patients;
    const q = searchQuery.toLowerCase();
    return patients.filter(p =>
      p.id.toLowerCase().includes(q) ||
      String(p.age).includes(q) ||
      String(p.hba1c_v1).includes(q) ||
      (p.source && p.source.toLowerCase().includes(q))
    );
  }, [patients, searchQuery]);

  return (
    <div>
      {/* Retrain Progress & Continuous Learning Header Banner */}
      <div className="card" style={{marginBottom:24,background:'var(--bg-card)',borderColor:'var(--primary-border)'}}>
        <div style={{display:'flex',justifyContent:'space-between',alignItems:'flex-start',flexWrap:'wrap',gap:16}}>
          <div>
            <div style={{display:'flex',alignItems:'center',gap:8}}>
              <span className="badge badge-primary font-mono">Continuous Learning Loop</span>
              <span className="badge badge-neutral font-mono">Champion: {stats?.champion_version || 'v1'}</span>
            </div>
            <h1 style={{fontSize:22,fontWeight:700,marginTop:8,letterSpacing:'-0.01em'}}>
              Clinical Registry & Ground Truth Outcome Capture
            </h1>
            <p style={{fontSize:13,color:'var(--text-muted)',maxWidth:680,marginTop:4}}>
              DiaCDSS strictly retrains on clinician-verified real-world patient outcomes, never on unverified model predictions.
              Once 50 verified outcomes accumulate, model retraining triggers with frozen holdout validation.
            </p>
          </div>

          <div style={{minWidth:260,background:'var(--bg-muted)',borderRadius:'var(--radius-md)',padding:16,border:'1px solid var(--border-default)'}}>
            <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:8}}>
              <span style={{fontSize:12,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)'}}>
                Next Retrain Progress
              </span>
              <span className="font-mono" style={{fontSize:13,fontWeight:700,color:'var(--primary)'}}>
                {stats?.new_labeled_since_retrain || 0} / {stats?.retrain_threshold || 50}
              </span>
            </div>
            <div className="retrain-progress-bar">
              <div className="retrain-progress-fill" style={{width:`${stats?.progress_percent || 0}%`}} />
            </div>
            <div style={{display:'flex',justifyContent:'space-between',fontSize:11,color:'var(--text-muted)',marginTop:6}}>
              <span>{stats?.progress_percent || 0}% threshold reached</span>
              <span>Need {Math.max(0, (stats?.retrain_threshold || 50) - (stats?.new_labeled_since_retrain || 0))} more</span>
            </div>
          </div>
        </div>

        <div style={{marginTop:16,paddingTop:14,borderTop:'1px solid var(--border-default)',display:'flex',alignItems:'center',gap:18,flexWrap:'wrap',fontSize:12,color:'var(--text-secondary)'}}>
          <div>Verified Cohort Labeled: <strong className="font-mono">{stats?.total_labeled || 4200}</strong></div>
          <div>•</div>
          <div>Pending Outcomes: <strong className="font-mono" style={{color: stats?.pending_outcomes > 0 ? 'var(--warning)' : undefined}}>{stats?.pending_outcomes || 0}</strong></div>
          <div>•</div>
          <div>Clinician Entries: <strong className="font-mono">{stats?.doctor_patients || 0}</strong></div>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:16,flexWrap:'wrap',gap:12}}>
        <div style={{display:'flex',gap:8,alignItems:'center',flexWrap:'wrap'}}>
          <div className="segmented-control">
            <button
              className={`segmented-btn ${tab === 'pending_outcome' ? 'active' : ''}`}
              onClick={() => setTab('pending_outcome')}
            >
              Pending Follow-up ({tab === 'pending_outcome' ? totalCount : '...'})
            </button>
            <button
              className={`segmented-btn ${tab === 'labeled' ? 'active' : ''}`}
              onClick={() => setTab('labeled')}
            >
              Recorded Outcomes
            </button>
            <button
              className={`segmented-btn ${tab === 'all' ? 'active' : ''}`}
              onClick={() => setTab('all')}
            >
              All Registry Records
            </button>
          </div>

          <select
            className="input-text"
            style={{padding:'7px 12px',fontSize:12,width:'auto'}}
            value={sourceFilter}
            onChange={e => setSourceFilter(e.target.value)}
          >
            <option value="all">All Sources</option>
            <option value="doctor_entry">Clinician Entries Only</option>
            <option value="simulated">Simulated Entries</option>
            <option value="original_dataset">Historical Cohort (4,200)</option>
          </select>
        </div>

        <div style={{display:'flex',gap:8,alignItems:'center'}}>
          <div className="input-wrap" style={{width:220}}>
            <input
              type="text"
              placeholder="Search ID, age, HbA1c…"
              className="input-text"
              style={{padding:'7px 10px 7px 30px',fontSize:12}}
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
            />
            <span style={{position:'absolute',left:10,top:'50%',transform:'translateY(-50%)',color:'var(--text-muted)'}}>
              <Icon name="search" size={13} />
            </span>
          </div>

          <button className="btn btn-secondary btn-sm" onClick={fetchPatients} title="Refresh patient records">
            <Icon name="refreshCw" size={13} /> Refresh
          </button>
        </div>
      </div>

      {/* Patient Registry Table */}
      <div className="card" style={{padding:0,overflow:'hidden'}}>
        {loading ? (
          <div style={{padding:'40px 20px',textAlign:'center',color:'var(--text-muted)'}}>
            Loading clinical patient records…
          </div>
        ) : filteredPatients.length === 0 ? (
          <div style={{padding:'50px 20px',textAlign:'center'}}>
            <Icon name="clipboard" size={32} color="var(--text-muted)" />
            <div style={{fontSize:15,fontWeight:600,marginTop:12}}>No patient records found</div>
            <div style={{fontSize:13,color:'var(--text-muted)',marginTop:4,maxWidth:420,margin:'4px auto 16px'}}>
              {tab === 'pending_outcome'
                ? 'All entered patients currently have verified clinical outcomes recorded.'
                : 'No records matched the selected filters.'}
            </div>
            <button className="btn btn-primary btn-sm" onClick={() => onSelectPatient && onSelectPatient(null)}>
              Intake New Patient in Predict
            </button>
          </div>
        ) : (
          <div className="table-responsive">
            <table className="clinical-table">
              <thead>
                <tr>
                  <th>Patient ID</th>
                  <th>Source / Intake</th>
                  <th>Baseline Profile</th>
                  <th>Model Prediction</th>
                  <th>Clinical Outcome</th>
                  <th style={{textAlign:'right'}}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredPatients.map(p => (
                  <tr key={p.id}>
                    <td>
                      <div className="font-mono" style={{fontWeight:600}}>
                        #{p.id.slice(0, 8)}
                      </div>
                      <div style={{fontSize:11,color:'var(--text-muted)'}}>
                        {new Date(p.created_at).toLocaleDateString()}
                      </div>
                    </td>
                    <td>
                      <span className={`badge ${p.source === 'doctor_entry' ? 'badge-primary' : 'badge-neutral'}`} style={{fontSize:11}}>
                        {p.source === 'doctor_entry' ? 'Clinician' : p.source === 'simulated' ? 'Simulated' : 'Cohort Seed'}
                      </span>
                    </td>
                    <td>
                      <div>
                        <strong>{p.age}y</strong> {p.gender === 1 ? 'M' : 'F'} · BMI <strong>{p.bmi}</strong>
                      </div>
                      <div style={{fontSize:11.5,color:'var(--text-muted)'}}>
                        HbA1c: <strong style={{color: p.hba1c_v1 > 7.0 ? 'var(--warning)' : 'var(--success)'}}>{p.hba1c_v1}%</strong> · Glucose: {p.glucose_v1} mg/dL
                      </div>
                    </td>
                    <td>
                      {p.prediction ? (
                        <div>
                          <span className={`badge ${p.prediction.label === 0 ? 'badge-success' : 'badge-warning'}`} style={{fontSize:11}}>
                            {p.prediction.label === 0 ? 'Likely Effective' : 'Not Effective'} ({p.prediction.prob_effective}%)
                          </span>
                          <div style={{fontSize:10.5,color:'var(--text-muted)',marginTop:2}}>
                            Phenotype C{p.prediction.cluster_id}
                          </div>
                        </div>
                      ) : (
                        <span style={{fontSize:11,color:'var(--text-muted)'}}>No prediction logged</span>
                      )}
                    </td>
                    <td>
                      {p.outcome ? (
                        <div>
                          <span className={`badge ${p.outcome.outcome_label === 0 ? 'badge-success' : 'badge-danger'}`} style={{fontSize:11}}>
                            <Icon name="checkCircle" size={12} /> {p.outcome.outcome_text}
                          </span>
                          <div style={{fontSize:11,color:'var(--text-muted)',marginTop:2}}>
                            Follow-up: <strong>{p.outcome.followup_hba1c ? `${p.outcome.followup_hba1c}%` : 'Direct Label'}</strong>
                          </div>
                        </div>
                      ) : (
                        <span className="badge badge-warning" style={{fontSize:11}}>
                          <Icon name="clock" size={12} /> Awaiting Follow-up
                        </span>
                      )}
                    </td>
                    <td style={{textAlign:'right'}}>
                      <div style={{display:'inline-flex',gap:6}}>
                        <button
                          className={`btn ${p.outcome ? 'btn-secondary' : 'btn-primary'} btn-sm`}
                          style={{fontSize:11.5,padding:'5px 10px'}}
                          onClick={() => setActiveOutcomePatient(p)}
                        >
                          <Icon name="clipboard" size={12} /> {p.outcome ? 'Edit Outcome' : 'Record Outcome'}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Outcome Entry Modal */}
      {activeOutcomePatient && (
        <OutcomeModal
          patient={activeOutcomePatient}
          user={user}
          onClose={() => setActiveOutcomePatient(null)}
          onSuccess={() => {
            fetchPatients();
            if (onStatsUpdate) onStatsUpdate();
          }}
          showToast={showToast}
        />
      )}
    </div>
  );
}

// ── RESEARCH INSIGHTS COMPONENT (2x2 Heatmap, Fixed Donut, Trend Line) ─────
function InsightsView({ insights, clusters, stats, showToast }) {
  const [trendImg, setTrendImg] = useState(null);
  const [trendLoading, setTrendLoading] = useState(false);
  const [trendError, setTrendError] = useState(null);

  const fetchTrendImage = useCallback(() => {
    setTrendLoading(true);
    setTrendError(null);
    apiRequest('/plot/hba1c_trend')
      .then(res => {
        let src = res?.image;
        if (src && !src.startsWith('data:')) {
          src = `data:image/png;base64,${src}`;
        }
        setTrendImg(src);
        setTrendLoading(false);
      })
      .catch(err => {
        setTrendError(err.message || 'Unable to load HbA1c trajectory plot');
        setTrendLoading(false);
      });
  }, []);

  useEffect(() => {
    fetchTrendImage();
  }, [fetchTrendImage]);

  if (!insights || !clusters) {
    return <div className="card">Loading live model research insights…</div>;
  }

  // Prioritize active champion metrics from live stats if available
  const best = stats?.metrics || insights.model_results[insights.best_model];
  const cm = best.confusion_matrix; // [[TN, FP], [FN, TP]]

  return (
    <div>
      <div style={{marginBottom:20}}>
        <div style={{display:'flex',alignItems:'center',gap:8,marginBottom:4}}>
          <h1 style={{fontSize:22,fontWeight:700}}>Research & Machine Learning Insights</h1>
          <span className="badge badge-neutral font-mono">Champion: {stats?.champion_version || 'v1'}</span>
        </div>
        <p style={{fontSize:13,color:'var(--text-muted)'}}>
          Evaluation metrics, confusion matrices, and feature importance distributions across the {stats?.total_patients || 4200} cohort.
        </p>
      </div>

      {/* Model KPI Row */}
      <div className="grid-4" style={{marginBottom:24}}>
        {[
          { label: 'Accuracy', val: `${(best.accuracy * 100).toFixed(1)}%`, sub: 'Frozen holdout test' },
          { label: 'ROC-AUC', val: best.roc_auc.toFixed(4), sub: `Champion (${stats?.champion_version || 'v1'})` },
          { label: 'Precision', val: `${(best.precision * 100).toFixed(1)}%`, sub: 'Effective class target' },
          { label: 'Recall', val: `${(best.recall * 100).toFixed(1)}%`, sub: 'Minority sensitivity' }
        ].map(kpi => (
          <div key={kpi.label} className="card">
            <div style={{fontSize:11,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)',marginBottom:6}}>{kpi.label}</div>
            <div className="font-mono" style={{fontSize:26,fontWeight:700}}>{kpi.val}</div>
            <div style={{fontSize:12,color:'var(--text-muted)',marginTop:2}}>{kpi.sub}</div>
          </div>
        ))}
      </div>

      {/* 2x2 Heatmap Confusion Matrix & Model Comparison */}
      <div className="grid-2" style={{marginBottom:24}}>
        <div className="card">
          <div className="card-header">
            <div className="card-title-group">
              <div className="card-title">Confusion Matrix Heatmap ({insights.best_model})</div>
              <div className="card-subtitle">Test evaluation set (840 patients stratified frozen holdout)</div>
            </div>
          </div>

          <div style={{display:'grid',gridTemplateColumns:'80px 1fr 1fr',gap:8,textAlign:'center',fontSize:13}}>
            <div />
            <div style={{fontWeight:600,color:'var(--text-muted)'}}>Pred: Effective (0)</div>
            <div style={{fontWeight:600,color:'var(--text-muted)'}}>Pred: Ineffective (1)</div>

            <div style={{display:'flex',alignItems:'center',justifyContent:'center',fontWeight:600,color:'var(--text-muted)'}}>
              True: 0
            </div>
            <div style={{background:'rgba(16,185,129,0.18)',padding:16,borderRadius:8,border:'1px solid var(--success-border)'}}>
              <div className="font-mono" style={{fontSize:20,fontWeight:700,color:'var(--success)'}}>{cm[0][0]}</div>
              <div style={{fontSize:11,color:'var(--text-muted)'}}>True Effective (TN)</div>
            </div>
            <div style={{background:'rgba(239,68,68,0.1)',padding:16,borderRadius:8,border:'1px solid var(--danger-border)'}}>
              <div className="font-mono" style={{fontSize:20,fontWeight:700,color:'var(--danger)'}}>{cm[0][1]}</div>
              <div style={{fontSize:11,color:'var(--text-muted)'}}>False Ineffective (FP)</div>
            </div>

            <div style={{display:'flex',alignItems:'center',justifyContent:'center',fontWeight:600,color:'var(--text-muted)'}}>
              True: 1
            </div>
            <div style={{background:'rgba(239,68,68,0.1)',padding:16,borderRadius:8,border:'1px solid var(--danger-border)'}}>
              <div className="font-mono" style={{fontSize:20,fontWeight:700,color:'var(--danger)'}}>{cm[1][0]}</div>
              <div style={{fontSize:11,color:'var(--text-muted)'}}>False Effective (FN)</div>
            </div>
            <div style={{background:'rgba(16,185,129,0.18)',padding:16,borderRadius:8,border:'1px solid var(--success-border)'}}>
              <div className="font-mono" style={{fontSize:20,fontWeight:700,color:'var(--success)'}}>{cm[1][1]}</div>
              <div style={{fontSize:11,color:'var(--text-muted)'}}>True Ineffective (TP)</div>
            </div>
          </div>
        </div>

        {/* Proportional Feature Importance */}
        <div className="card">
          <div className="card-header">
            <div className="card-title-group">
              <div className="card-title">Feature Importance Distribution</div>
              <div className="card-subtitle">Random Forest Gini impurity reduction</div>
            </div>
          </div>

          <div style={{display:'flex',flexDirection:'column',gap:9}}>
            {Object.entries(insights.feature_importance).slice(0, 7).map(([feat, imp]) => {
              const pct = (imp * 100).toFixed(1);
              return (
                <div key={feat} style={{display:'grid',gridTemplateColumns:'120px 1fr 50px',alignItems:'center',gap:12}}>
                  <span style={{fontSize:12.5,fontWeight:600}}>{feat}</span>
                  <div style={{height:7,background:'var(--bg-muted)',borderRadius:6,overflow:'hidden'}}>
                    <div style={{width:`${Math.min(100, imp * 450)}%`,height:'100%',background:'var(--primary)'}} />
                  </div>
                  <span className="font-mono" style={{fontSize:12,color:'var(--text-muted)',textAlign:'right'}}>{pct}%</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* HbA1c Trend Visual with Loading, Error & Retry state */}
      <div className="card">
        <div className="card-header">
          <div className="card-title-group">
            <div className="card-title">
              <Icon name="activity" size={17} color="var(--primary)" /> HbA1c Trajectory from Visit 1 to Visit 3
            </div>
            <div className="card-subtitle">Empirical cohort transition distributions across visits</div>
          </div>
          <button
            className="btn btn-secondary btn-sm"
            onClick={fetchTrendImage}
            disabled={trendLoading}
            title="Reload plot from backend"
          >
            <Icon name="refreshCw" size={13} /> {trendLoading ? 'Loading…' : 'Refresh Plot'}
          </button>
        </div>

        {trendLoading && (
          <div style={{padding:'40px 20px',textAlign:'center'}}>
            <div className="skeleton" style={{width:'100%',maxWidth:640,height:260,margin:'0 auto',borderRadius:8}} />
            <div style={{marginTop:12,fontSize:13,color:'var(--text-muted)'}}>
              Rendering cohort longitudinal HbA1c trajectory plot…
            </div>
          </div>
        )}

        {trendError && !trendLoading && (
          <div style={{padding:'30px 20px',textAlign:'center',background:'var(--bg-muted)',borderRadius:8,border:'1px dashed var(--border-strong)'}}>
            <Icon name="alertTriangle" size={28} color="var(--warning)" />
            <div style={{fontSize:14,fontWeight:600,marginTop:8}}>Plot Unavailable</div>
            <div style={{fontSize:12.5,color:'var(--text-muted)',marginTop:4,maxWidth:420,margin:'4px auto 14px'}}>
              {trendError}. Verify that backend is running and plot artifacts are generated in models/plots/.
            </div>
            <button className="btn btn-secondary btn-sm" onClick={fetchTrendImage}>
              <Icon name="refreshCw" size={13} /> Retry Loading Plot
            </button>
          </div>
        )}

        {trendImg && !trendLoading && !trendError && (
          <div style={{textAlign:'center'}}>
            <img
              src={trendImg}
              alt="HbA1c Trajectory Trend"
              style={{maxWidth:'100%',height:'auto',borderRadius:8,border:'1px solid var(--border-default)'}}
              onError={() => setTrendError('Image rendering failed. Verify image data format.')}
            />
            <div style={{marginTop:10,fontSize:12,color:'var(--text-muted)'}}>
              Longitudinal tracking of glycemic trajectory shows mean reduction patterns stratified by baseline adherence and pharmacological regimen.
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ── OVERVIEW COMPONENT (Clean Landing Dashboard) ───────────────────────────
function OverviewView({ insights, clusters, stats, onNavigate }) {
  if (!insights || !clusters) {
    return <div className="card">Loading system overview…</div>;
  }

  const best = stats?.metrics || insights.model_results[insights.best_model];

  return (
    <div>
      <div style={{marginBottom:24}}>
        <div style={{display:'flex',alignItems:'center',gap:8,marginBottom:4}}>
          <h1 style={{fontSize:24,fontWeight:700}}>Clinical Decision Support Overview</h1>
          <span className="badge badge-primary font-mono">Champion: {stats?.champion_version || 'v1'}</span>
        </div>
        <p style={{fontSize:14,color:'var(--text-muted)'}}>
          DiaCDSS — Type 2 Diabetes treatment response stratification, continuous learning registry & causal analysis.
        </p>
      </div>

      {/* Top Metric Cards */}
      <div className="grid-4" style={{marginBottom:24}}>
        <div className="card">
          <div style={{fontSize:11,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)',marginBottom:6}}>Dataset Size</div>
          <div className="font-mono" style={{fontSize:28,fontWeight:700}}>{stats?.total_patients || insights.dataset_size}</div>
          <div style={{fontSize:12,color:'var(--text-muted)',marginTop:2}}>Total cohort ({stats?.doctor_patients || 0} clinician entries)</div>
        </div>
        <div className="card">
          <div style={{fontSize:11,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)',marginBottom:6}}>Champion Model</div>
          <div className="font-mono" style={{fontSize:28,fontWeight:700,color:'var(--primary)'}}>
            {best.roc_auc.toFixed(4)}
          </div>
          <div style={{fontSize:12,color:'var(--text-muted)',marginTop:2}}>ROC-AUC on Frozen Holdout</div>
        </div>
        <div className="card">
          <div style={{fontSize:11,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)',marginBottom:6}}>Phenotype Clusters</div>
          <div className="font-mono" style={{fontSize:28,fontWeight:700}}>{clusters.optimal_k}</div>
          <div style={{fontSize:12,color:'var(--text-muted)',marginTop:2}}>KMeans stratification</div>
        </div>
        <div className="card">
          <div style={{fontSize:11,fontWeight:700,textTransform:'uppercase',color:'var(--text-muted)',marginBottom:6}}>Continuous Learning</div>
          <div className="font-mono" style={{fontSize:28,fontWeight:700,color:'var(--success)'}}>
            {stats ? `${stats.new_labeled_since_retrain} / ${stats.retrain_threshold}` : '0 / 50'}
          </div>
          <div style={{fontSize:12,color:'var(--text-muted)',marginTop:2}}>
            Labeled ({stats?.progress_percent || 0}% toward retrain)
          </div>
        </div>
      </div>

      {/* Interactive Feature Navigation Cards */}
      <div className="grid-3" style={{marginBottom:24}}>
        <div
          className="card" style={{cursor:'pointer',transition:'all 0.15s ease'}}
          onClick={() => onNavigate('predict')}
        >
          <div style={{display:'flex',alignItems:'center',gap:10,marginBottom:10}}>
            <div style={{padding:8,borderRadius:8,background:'var(--primary-tint)',color:'var(--primary)'}}>
              <Icon name="heartPulse" size={20} />
            </div>
            <div style={{fontSize:16,fontWeight:700}}>Drug Response Predictor</div>
          </div>
          <p style={{fontSize:13,color:'var(--text-secondary)',lineHeight:1.5}}>
            Input patient baseline labs and medications to generate calibrated effectiveness probabilities and cluster assignment.
          </p>
        </div>

        <div
          className="card" style={{cursor:'pointer',transition:'all 0.15s ease'}}
          onClick={() => onNavigate('counterfactual')}
        >
          <div style={{display:'flex',alignItems:'center',gap:10,marginBottom:10}}>
            <div style={{padding:8,borderRadius:8,background:'var(--info-tint)',color:'var(--info)'}}>
              <Icon name="zap" size={20} />
            </div>
            <div style={{fontSize:16,fontWeight:700}}>What-If Simulator</div>
          </div>
          <p style={{fontSize:13,color:'var(--text-secondary)',lineHeight:1.5}}>
            Simulate adherence improvements and regimen modifications with interactive before/after probability comparisons.
          </p>
        </div>

        <div
          className="card" style={{cursor:'pointer',transition:'all 0.15s ease'}}
          onClick={() => onNavigate('causal')}
        >
          <div style={{display:'flex',alignItems:'center',gap:10,marginBottom:10}}>
            <div style={{padding:8,borderRadius:8,background:'var(--success-tint)',color:'var(--success)'}}>
              <Icon name="microscope" size={20} />
            </div>
            <div style={{fontSize:16,fontWeight:700}}>Causal CATE Estimator</div>
          </div>
          <p style={{fontSize:13,color:'var(--text-secondary)',lineHeight:1.5}}>
            Doubly robust AIPW and EconML X-Learner conditional add-on effects with Forest Plot confidence intervals.
          </p>
        </div>
      </div>

      {/* Model Specifications & Regulatory Notice */}
      <div className="card" style={{borderLeft:'4px solid var(--primary)'}}>
        <div style={{display:'flex',gap:14,alignItems:'flex-start'}}>
          <Icon name="alertTriangle" size={22} color="var(--primary)" />
          <div>
            <div style={{fontSize:14,fontWeight:700,marginBottom:4}}>Clinical Decision Support Safety Scope</div>
            <p style={{fontSize:13,color:'var(--text-secondary)',lineHeight:1.6}}>
              CAUSE2CURE is an investigational prototype built for academic and clinical workflow research. All machine learning predictions are probabilistic estimates derived from baseline Visit 1 observations and must be corroborated by clinical evaluation before therapeutic changes.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

// ── ROOT APPLICATION CONTAINER (Global State, Shell, Theme, Command Palette) ──
function App() {
  const [user, setUser] = useState(null);
  const [page, setPage] = useState('overview');
  const [patient, setPatient] = useState(() => {
    try {
      const saved = sessionStorage.getItem(ACTIVE_PATIENT_KEY);
      return saved ? JSON.parse(saved) : DEFAULT_PATIENT;
    } catch (_) {
      return DEFAULT_PATIENT;
    }
  });

  const [insights, setInsights] = useState(null);
  const [clusters, setClusters] = useState(null);
  const [stats, setStats] = useState(null);
  const [theme, setTheme] = useState(() => localStorage.getItem('cause2cure_theme') || 'light');
  const [viewMode, setViewMode] = useState('clinical');
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [showCommandPalette, setShowCommandPalette] = useState(false);
  const [activeOutcomePatient, setActiveOutcomePatient] = useState(null);
  const [toasts, setToasts] = useState([]);

  // Theme application
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('cause2cure_theme', theme);
  }, [theme]);

  const toggleTheme = () => setTheme(prev => prev === 'light' ? 'dark' : 'light');

  // Sync active patient to session storage
  useEffect(() => {
    try {
      if (patient) sessionStorage.setItem(ACTIVE_PATIENT_KEY, JSON.stringify(patient));
      else sessionStorage.removeItem(ACTIVE_PATIENT_KEY);
    } catch (_) {}
  }, [patient]);

  // Fetch live stats
  const fetchStats = useCallback(() => {
    apiRequest('/stats')
      .then(s => setStats(s))
      .catch(() => {});
  }, []);

  // Fetch initial insights, clusters & live stats
  useEffect(() => {
    if (!user) return;
    Promise.all([
      apiRequest('/insights'),
      apiRequest('/clusters'),
      apiRequest('/stats').catch(() => null)
    ])
      .then(([i, c, s]) => {
        setInsights(i);
        setClusters(c);
        if (s) setStats(s);
      })
      .catch(e => showToast(e.message, 'danger'));
  }, [user]);

  // Toast notification dispatcher
  const showToast = useCallback((message, type = 'info') => {
    const id = Date.now();
    setToasts(prev => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts(prev => prev.filter(t => t.id !== id));
    }, 3800);
  }, []);

  // Keyboard shortcut Ctrl+K for command palette
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setShowCommandPalette(prev => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  if (!user) {
    return <LoginView onLogin={setUser} />;
  }

  const navItems = [
    { group: 'CLINICAL WORKFLOW', items: [
      { id: 'predict', label: 'Predict & Intake', icon: 'heartPulse' },
      { id: 'outcomes', label: 'Pending Outcomes', icon: 'clipboard', badge: stats?.pending_outcomes },
      { id: 'counterfactual', label: 'What-If Simulator', icon: 'zap' },
      { id: 'causal', label: 'Causal Analysis', icon: 'microscope' },
      { id: 'assessment', label: 'Patient Assessment', icon: 'stethoscope' }
    ]},
    { group: 'POPULATION & MODEL', items: [
      { id: 'overview', label: 'System Overview', icon: 'home' },
      { id: 'insights', label: 'Research Insights', icon: 'barChart' }
    ]}
  ];

  return (
    <div className="app-shell">
      {/* ── CONSTANT-WIDTH SIDEBAR ── */}
      <aside className={`sidebar ${isSidebarCollapsed ? 'collapsed' : ''}`}>
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-logo">C2C</div>
            {!isSidebarCollapsed && (
              <div className="brand-text">
                <span className="brand-title">CAUSE2CURE</span>
                <span className="brand-subtitle">Clinical Decision Support</span>
              </div>
            )}
          </div>
        </div>

        <nav className="sidebar-nav">
          {navItems.map(grp => (
            <div key={grp.group}>
              {!isSidebarCollapsed && <div className="nav-group-title">{grp.group}</div>}
              <div className="nav-list">
                {grp.items.map(item => (
                  <button
                    key={item.id}
                    className={`nav-btn ${page === item.id ? 'active' : ''}`}
                    onClick={() => setPage(item.id)}
                    title={isSidebarCollapsed ? item.label : undefined}
                  >
                    <span className="nav-icon">
                      <Icon name={item.icon} size={18} />
                    </span>
                    {!isSidebarCollapsed && (
                      <span style={{flex:1,display:'flex',justifyContent:'space-between',alignItems:'center'}}>
                        <span>{item.label}</span>
                        {item.badge !== undefined && item.badge > 0 && (
                          <span className="badge badge-warning font-mono" style={{padding:'1px 6px',fontSize:10.5,borderRadius:10}}>
                            {item.badge}
                          </span>
                        )}
                      </span>
                    )}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="doctor-card">
            <div className="doctor-avatar">DS</div>
            {!isSidebarCollapsed && (
              <div className="doctor-info">
                <div className="doctor-name">{user.name}</div>
                <div className="doctor-role">{user.role}</div>
              </div>
            )}
          </div>
          {!isSidebarCollapsed && (
            <button className="btn-signout" onClick={() => setUser(null)}>
              <Icon name="logOut" size={14} /> Sign Out
            </button>
          )}
        </div>
      </aside>

      {/* ── MAIN WORKSPACE ── */}
      <div className={`main-wrapper ${isSidebarCollapsed ? 'expanded' : ''}`}>
        {/* TOP BAR */}
        <header className="top-bar">
          <div className="top-left">
            <button
              className="icon-btn"
              onClick={() => setIsSidebarCollapsed(!isSidebarCollapsed)}
              title="Toggle sidebar"
            >
              <Icon name={isSidebarCollapsed ? "chevronRight" : "chevronLeft"} size={16} />
            </button>
            <div className="page-breadcrumb">
              <span>DiaCDSS</span> / <strong>{page.toUpperCase()}</strong>
            </div>
          </div>

          <div className="top-right">
            <button className="search-trigger" onClick={() => setShowCommandPalette(true)}>
              <Icon name="search" size={14} />
              <span>Search or jump…</span>
              <span className="kbd-chip">Ctrl K</span>
            </button>

            <div className="segmented-control">
              <button
                className={`segmented-btn ${viewMode === 'clinical' ? 'active' : ''}`}
                onClick={() => setViewMode('clinical')}
              >
                Clinical
              </button>
              <button
                className={`segmented-btn ${viewMode === 'research' ? 'active' : ''}`}
                onClick={() => setViewMode('research')}
              >
                Research
              </button>
            </div>

            <button className="icon-btn" onClick={toggleTheme} title="Toggle dark/light mode">
              <Icon name={theme === 'dark' ? "sun" : "moon"} size={16} />
            </button>
          </div>
        </header>

        {/* ── STICKY PATIENT CONTEXT BAR (REPLACING THE BROKEN RAW TEXT) ── */}
        <div className="patient-context-bar">
          <div className="pc-left">
            <span className="badge badge-success">
              <span style={{width:6,height:6,borderRadius:'50%',background:'var(--success)'}} />
              Active Patient
            </span>
            <div className="pc-divider" />
            <div className="pc-metric">
              <span className="pc-metric-label">Age / Sex:</span>
              <span className="pc-metric-value">{patient.age}y {patient.gender === 1 ? 'M' : 'F'}</span>
            </div>
            <div className="pc-metric">
              <span className="pc-metric-label">BMI:</span>
              <span className="pc-metric-value">{patient.bmi}</span>
            </div>
            <div className="pc-metric">
              <span className="pc-metric-label">Baseline HbA1c:</span>
              <span className="pc-metric-value" style={{color: patient.hba1c_v1 > 7.0 ? 'var(--warning)' : 'var(--success)'}}>
                {patient.hba1c_v1}%
              </span>
            </div>
            <div className="pc-metric">
              <span className="pc-metric-label">Glucose:</span>
              <span className="pc-metric-value">{patient.glucose_v1} mg/dL</span>
            </div>
          </div>

          <div className="pc-right">
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => setPage('predict')}
            >
              Edit in Predict
            </button>
          </div>
        </div>

        {/* ── ACTIVE VIEW ROUTER ── */}
        <main className="page-content">
          {page === 'overview' && (
            <OverviewView insights={insights} clusters={clusters} stats={stats} onNavigate={setPage} />
          )}
          {page === 'predict' && (
            <PredictView
              patient={patient}
              onPatientChange={setPatient}
              onOpenWhatIf={() => setPage('counterfactual')}
              onOpenAssessment={() => setPage('assessment')}
              onGoOutcomes={() => setPage('outcomes')}
              onOpenOutcomeModal={(p) => setActiveOutcomePatient(p)}
              onOutcomeRecorded={fetchStats}
              stats={stats}
              viewMode={viewMode}
              showToast={showToast}
            />
          )}
          {page === 'outcomes' && (
            <PendingOutcomesView
              stats={stats}
              user={user}
              onStatsUpdate={fetchStats}
              showToast={showToast}
              onSelectPatient={(p) => {
                if (p) setPatient(p);
                setPage('predict');
              }}
            />
          )}
          {page === 'counterfactual' && (
            <CounterfactualView
              patient={patient}
              onGoPredict={() => setPage('predict')}
              showToast={showToast}
            />
          )}
          {page === 'causal' && (
            <CausalView
              patient={patient}
              onGoPredict={() => setPage('predict')}
              showToast={showToast}
            />
          )}
          {page === 'assessment' && (
            <AssessmentView
              patient={patient}
              onGoPredict={() => setPage('predict')}
              showToast={showToast}
            />
          )}
          {page === 'insights' && (
            <InsightsView insights={insights} clusters={clusters} stats={stats} showToast={showToast} />
          )}
        </main>
      </div>

      {/* Global Outcome Capture Modal */}
      {activeOutcomePatient && (
        <OutcomeModal
          patient={activeOutcomePatient}
          user={user}
          onClose={() => setActiveOutcomePatient(null)}
          onSuccess={() => {
            fetchStats();
          }}
          showToast={showToast}
        />
      )}

      {/* ── GLOBAL TOAST NOTIFICATIONS ── */}
      <div className="toast-container">
        {toasts.map(t => (
          <div key={t.id} className="toast">
            <Icon
              name={t.type === 'success' ? 'check' : t.type === 'danger' ? 'alertTriangle' : 'info'}
              size={16}
              color={t.type === 'success' ? 'var(--success)' : t.type === 'danger' ? 'var(--danger)' : 'var(--primary)'}
            />
            <span>{t.message}</span>
          </div>
        ))}
      </div>

      {/* ── COMMAND PALETTE (CTRL+K) MODAL ── */}
      {showCommandPalette && (
        <div className="modal-overlay" onClick={() => setShowCommandPalette(false)}>
          <div className="modal-dialog" onClick={e => e.stopPropagation()}>
            <div style={{padding:'14px 18px',borderBottom:'1px solid var(--border-default)',display:'flex',alignItems:'center',gap:10}}>
              <Icon name="search" size={18} color="var(--text-muted)" />
              <input
                autoFocus
                type="text"
                className="input-text"
                placeholder="Type a command or jump to page…"
                style={{border:'none',background:'transparent',padding:0}}
                onKeyDown={e => {
                  if (e.key === 'Escape') setShowCommandPalette(false);
                }}
              />
            </div>

            <div style={{padding:'12px',maxHeight:340,overflowY:'auto'}}>
              <div style={{fontSize:11,fontWeight:700,color:'var(--text-muted)',textTransform:'uppercase',padding:'4px 8px'}}>
                Pages
              </div>
              {[
                { id: 'predict', label: 'Go to Predict & Patient Intake' },
                { id: 'counterfactual', label: 'Go to What-If Simulator' },
                { id: 'causal', label: 'Go to Causal Treatment Effects' },
                { id: 'assessment', label: 'Go to Integrated Assessment' },
                { id: 'insights', label: 'Go to Research Insights' },
                { id: 'overview', label: 'Go to System Overview' }
              ].map(cmd => (
                <button
                  key={cmd.id}
                  style={{
                    width:'100%',textAlign:'left',padding:'8px 12px',borderRadius:6,
                    fontSize:13,display:'flex',justifyContent:'space-between',alignItems:'center'
                  }}
                  className="nav-btn"
                  onClick={() => {
                    setPage(cmd.id);
                    setShowCommandPalette(false);
                  }}
                >
                  <span>{cmd.label}</span>
                  <Icon name="chevronRight" size={14} color="var(--text-muted)" />
                </button>
              ))}

              <div style={{fontSize:11,fontWeight:700,color:'var(--text-muted)',textTransform:'uppercase',padding:'12px 8px 4px'}}>
                Quick Actions
              </div>
              <button
                className="nav-btn"
                style={{width:'100%',padding:'8px 12px',borderRadius:6}}
                onClick={() => {
                  toggleTheme();
                  setShowCommandPalette(false);
                }}
              >
                <span>Toggle Theme ({theme === 'light' ? 'Dark' : 'Light'})</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── MOUNT REACT ROOT ───────────────────────────────────────────────────────
ReactDOM.createRoot(document.getElementById('root')).render(<App />);
