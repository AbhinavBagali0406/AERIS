import React, {
  useState,
  useEffect,
  useCallback,
  useMemo,
  useRef,
} from 'react';

import axios from 'axios';

import {
  Activity,
  ShieldCheck,
  ShieldAlert,
  Wrench,
  RefreshCw,
  Sun,
  Moon,
  Radio,
  Cpu,
  Binary,
  Crosshair,
  Gauge,
  Zap,
  Database,
  BrainCircuit,
  CircleDot,
} from 'lucide-react';

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from 'recharts';

const API_BASE_URL = 'http://127.0.0.1:8000';

/* =========================================================
   PARTICLE FIELD
   - Covers entire dashboard
   - Floating animation
   - Mouse-reactive parallax
========================================================= */

function ParticleField({ isDark }) {
  const containerRef = useRef(null);

  const particles = useMemo(() => {
    return Array.from({ length: 110 }, (_, i) => ({
      id: i,
      left: Math.random() * 100,
      top: Math.random() * 100,
      size: Math.random() * 2.2 + 0.7,
      depth: Math.random() * 0.8 + 0.2,
      duration: Math.random() * 18 + 12,
      delay: Math.random() * -20,
      driftX: Math.random() * 100 - 50,
      driftY: Math.random() * 100 - 50,
      opacity: Math.random() * 0.4 + 0.15,
    }));
  }, []);

  useEffect(() => {
    const container = containerRef.current;

    if (!container) return;

    let targetX = 0;
    let targetY = 0;

    let currentX = 0;
    let currentY = 0;

    let animationFrame;

    const handleMouseMove = (event) => {
      const x =
        event.clientX / window.innerWidth - 0.5;

      const y =
        event.clientY / window.innerHeight - 0.5;

      targetX = x;
      targetY = y;
    };

    const animate = () => {
      currentX += (targetX - currentX) * 0.045;
      currentY += (targetY - currentY) * 0.045;

      container.style.setProperty(
        '--mouse-x',
        `${currentX}`
      );

      container.style.setProperty(
        '--mouse-y',
        `${currentY}`
      );

      animationFrame =
        requestAnimationFrame(animate);
    };

    window.addEventListener(
      'mousemove',
      handleMouseMove,
      { passive: true }
    );

    animationFrame =
      requestAnimationFrame(animate);

    return () => {
      window.removeEventListener(
        'mousemove',
        handleMouseMove
      );

      cancelAnimationFrame(animationFrame);
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className={`particle-field ${
        isDark
          ? 'particles-dark'
          : 'particles-light'
      }`}
    >
      {/* Large atmospheric glows */}

      <div className="ambient-glow glow-one" />
      <div className="ambient-glow glow-two" />
      <div className="ambient-glow glow-three" />

      {/* Technical grid */}

      <div className="technical-grid" />

      {/* Floating particles */}

      {particles.map((particle) => (
        <span
          key={particle.id}
          className="floating-particle"
          style={{
            left: `${particle.left}%`,
            top: `${particle.top}%`,
            width: `${particle.size}px`,
            height: `${particle.size}px`,
            opacity: particle.opacity,
            animationDuration: `${particle.duration}s`,
            animationDelay: `${particle.delay}s`,
            '--depth': particle.depth,
            '--drift-x': `${particle.driftX}px`,
            '--drift-y': `${particle.driftY}px`,
          }}
        />
      ))}

      {/* Mouse-following ambient light */}

      <div className="mouse-glow" />
    </div>
  );
}

/* =========================================================
   APP
========================================================= */

export default function App() {
  const [frameIndex, setFrameIndex] =
    useState(607);

  const [inputVal, setInputVal] =
    useState('607');

  const [telemetry, setTelemetry] =
    useState(null);

  const [agentOutput, setAgentOutput] =
    useState(null);

  const [loading, setLoading] =
    useState(false);

  const [history, setHistory] =
    useState([]);

  const [theme, setTheme] =
    useState('dark');

  const isDark = theme === 'dark';

  /* =======================================================
     INPUT
  ======================================================= */

  const handleInputChange = (e) => {
    const val = e.target.value;

    setInputVal(val);

    const num = parseInt(val, 10);

    if (
      !isNaN(num) &&
      num >= 0 &&
      num <= 1000000
    ) {
      setFrameIndex(num);
    }
  };

  /* =======================================================
     THEME
  ======================================================= */

  const toggleTheme = () => {
    setTheme((previous) =>
      previous === 'dark'
        ? 'light'
        : 'dark'
    );
  };

  /* =======================================================
     TELEMETRY
  ======================================================= */

  const fetchTelemetryAndEvaluate =
    useCallback(async (index) => {
      setLoading(true);

      try {
        const frameRes =
          await axios.get(
            `${API_BASE_URL}/api/telemetry/frame?index=${index}`
          );

        if (
          frameRes.data &&
          frameRes.data.data
        ) {
          const frameData =
            frameRes.data.data;

          setTelemetry(frameData);

          setHistory((previous) => [
            ...previous.slice(-14),
            {
              time: `F-${index}`,
              actual:
                frameData.actual_egt,
              expected:
                frameData.expected_egt,
              residual:
                frameData.egt_residual,
            },
          ]);
        }

        const agentRes =
          await axios.post(
            `${API_BASE_URL}/api/agent/evaluate`,
            {
              frame_index: index,
            }
          );

        if (
          agentRes.data &&
          agentRes.data.agent_evaluation
        ) {
          setAgentOutput(
            agentRes.data.agent_evaluation
          );
        }
      } catch (error) {
        console.error(
          'GCS API Link Error:',
          error
        );
      } finally {
        setLoading(false);
      }
    }, []);

  /* =======================================================
     DEBOUNCED FETCH
  ======================================================= */

  useEffect(() => {
    const handler = setTimeout(() => {
      fetchTelemetryAndEvaluate(
        frameIndex
      );
    }, 250);

    return () => clearTimeout(handler);
  }, [
    frameIndex,
    fetchTelemetryAndEvaluate,
  ]);

  /* =======================================================
     ENGINE STATUS
  ======================================================= */

  const getEngineStatusClass = () => {
    if (!telemetry) return '';

    if (
      telemetry.engine_state ===
      'CRITICAL'
    ) {
      return isDark
        ? 'status-critical-dark'
        : 'status-critical-light';
    }

    if (
      telemetry.engine_state ===
        'WARNING' ||
      telemetry.engine_state ===
        'CAUTION'
    ) {
      return isDark
        ? 'status-warning-dark'
        : 'status-warning-light';
    }

    return isDark
      ? 'status-success-dark'
      : 'status-success-light';
  };

  /* =======================================================
     RENDER
  ======================================================= */

  return (
    <div
      className={`app-shell ${
        isDark
          ? 'theme-dark'
          : 'theme-light'
      }`}
    >

      {/* ===================================================
          GLOBAL PARTICLE SYSTEM
      =================================================== */}

      <ParticleField
        isDark={isDark}
      />

      {/* ===================================================
          HEADER
      =================================================== */}

      <header
        className={`main-header ${
          isDark
            ? 'header-dark'
            : 'header-light'
        }`}
      >

        <div className="header-grid">

          {/* =================================================
              LEFT BRAND
          ================================================= */}

          <div className="brand-section">

            <div className="brand-logo">

              <Radio
                className={`brand-logo-icon ${
                  isDark
                    ? 'text-cyan'
                    : 'text-blue'
                }`}
              />

              <span className="logo-orbit orbit-one" />

              <span className="logo-orbit orbit-two" />

              <span className="online-dot">
                <span className="online-ping" />
                <span className="online-core" />
              </span>

            </div>

            <div className="brand-text">

              <div className="brand-title-row">

                <h1
                  className={`brand-title ${
                    isDark
                      ? 'text-cyan'
                      : 'text-blue'
                  }`}
                >
                  AERIS
                </h1>

                <span
                  className={`brand-badge ${
                    isDark
                      ? 'badge-dark'
                      : 'badge-light'
                  }`}
                >
                  GCS
                </span>

              </div>

              <p className="brand-subtitle">
                AERO ENGINE RELIABILITY & INTEGRITY SYSTEM
              </p>

            </div>

          </div>

          {/* =================================================
              SMALL CENTER TITLE
          ================================================= */}

          <div className="header-center">

            <div
              className={`compact-title ${
                isDark
                  ? 'text-primary-dark'
                  : 'text-primary-light'
              }`}
            >
              ENGINE HEALTH MONITORING
            </div>

            <div
              className={`compact-subtitle ${
                isDark
                  ? 'text-muted-dark'
                  : 'text-muted-light'
              }`}
            >
              DIGITAL TWIN
              <span>•</span>
              TELEMETRY
              <span>•</span>
              AI ANALYTICS
            </div>

          </div>

          {/* =================================================
              RIGHT STATUS
          ================================================= */}

          <div className="header-actions">

            <div className="header-status">

              <span className="live-indicator">

                <span className="live-ping" />

                <span className="live-core" />

              </span>

              <div>

                <div className="status-label">
                  SYSTEM
                </div>

                <div className="status-value text-success">
                  ONLINE
                </div>

              </div>

            </div>

            {telemetry && (
              <div
                className={`engine-status ${getEngineStatusClass()}`}
              >

                <Activity className="status-pulse w-4 h-4" />

                <div>

                  <div className="status-label">
                    ENGINE
                  </div>

                  <div className="status-value">
                    {telemetry.engine_state}
                  </div>

                </div>

              </div>
            )}

            <button
              onClick={toggleTheme}
              className={`theme-toggle ${
                isDark
                  ? 'theme-toggle-dark'
                  : 'theme-toggle-light'
              }`}
              title="Toggle Theme"
            >
              {isDark ? (
                <Sun className="w-4 h-4" />
              ) : (
                <Moon className="w-4 h-4" />
              )}
            </button>

          </div>

        </div>

        <div className="header-accent">
          <div
            className={`header-accent-line ${
              isDark
                ? 'accent-dark'
                : 'accent-light'
            }`}
          />
        </div>

      </header>

      {/* ===================================================
          MAIN
      =================================================== */}

      <main className="main-container">

        {/* =================================================
            CONTROL BAR
        ================================================= */}

        <section
          className={`control-panel ${
            isDark
              ? 'panel-dark'
              : 'panel-light'
          } reveal-section`}
        >

          <div className="control-left">

            <div className="control-icon">
              <Binary className="w-5 h-5" />
            </div>

            <div>

              <label className="control-label">
                TELEMETRY FRAME
              </label>

              <input
                type="number"
                value={inputVal}
                onChange={
                  handleInputChange
                }
                min="0"
                max="1000000"
                className={`frame-input ${
                  isDark
                    ? 'input-dark'
                    : 'input-light'
                }`}
              />

            </div>

          </div>

          <div className="slider-container">

            <div className="slider-meta">

              <span>
                FRAME 000
              </span>

              <span className="slider-current">
                FRAME{' '}
                {String(
                  frameIndex
                ).padStart(3, '0')}
              </span>

              <span>
                FRAME 1000
              </span>

            </div>

            <input
              type="range"
              min="0"
              max="1000"
              value={Math.min(
                frameIndex,
                1000
              )}
              onChange={(e) => {
                const val =
                  Number(
                    e.target.value
                  );

                setFrameIndex(val);
                setInputVal(
                  val.toString()
                );
              }}
              className={`telemetry-slider ${
                isDark
                  ? 'slider-dark'
                  : 'slider-light'
              }`}
            />

          </div>

          <button
            onClick={() =>
              fetchTelemetryAndEvaluate(
                frameIndex
              )
            }
            className={`sync-button ${
              isDark
                ? 'sync-dark'
                : 'sync-light'
            }`}
          >

            <RefreshCw
              className={`w-4 h-4 ${
                loading
                  ? 'animate-spin'
                  : ''
              }`}
            />

            <span>
              {loading
                ? 'SYNCING'
                : 'SYNC'}
            </span>

          </button>

        </section>

        {/* =================================================
            SYSTEM PIPELINE
        ================================================= */}

        <section className="pipeline-strip reveal-section">

          <PipelineNode
            icon={<Database />}
            text="TELEMETRY"
          />

          <PipelineLine />

          <PipelineNode
            icon={<Gauge />}
            text="DIGITAL TWIN"
          />

          <PipelineLine />

          <PipelineNode
            icon={<BrainCircuit />}
            text="PREDICTION"
          />

          <PipelineLine />

          <PipelineNode
            icon={<Zap />}
            text="AI AGENT"
          />

        </section>

        {/* =================================================
            DASHBOARD
        ================================================= */}

        {telemetry && (
          <div className="dashboard-grid">

            {/* =================================================
                RUL PANEL
            ================================================= */}

            <section
              className={`dashboard-card ${
                isDark
                  ? 'card-dark'
                  : 'card-light'
              } reveal-section`}
            >

              <div className="card-header">

                <h2
                  className={
                    isDark
                      ? 'card-title-dark'
                      : 'card-title-light'
                  }
                >
                  <ShieldAlert />

                  THERMAL DEGRADATION & RUL
                </h2>

                <span className="card-tag">
                  {telemetry.source_dataset}
                </span>

              </div>

              <div className="rul-section">

                <div className="metric-heading">

                  <span>
                    REMAINING USEFUL LIFE
                  </span>

                  <strong
                    className={
                      isDark
                        ? 'text-cyan'
                        : 'text-blue'
                    }
                  >
                    {telemetry.rul_percent !==
                    null
                      ? `${telemetry.rul_percent.toFixed(
                          1
                        )}%`
                      : 'N/A'}
                  </strong>

                </div>

                <div
                  className={`rul-track ${
                    isDark
                      ? 'track-dark'
                      : 'track-light'
                  }`}
                >

                  <div
                    className={`rul-fill ${
                      (telemetry.rul_percent ||
                        100) < 30
                        ? 'rul-critical'
                        : (telemetry.rul_percent ||
                            100) < 60
                        ? 'rul-warning'
                        : 'rul-success'
                    }`}
                    style={{
                      width: `${Math.min(
                        100,
                        Math.max(
                          0,
                          telemetry.rul_percent ||
                            0
                        )
                      )}%`,
                    }}
                  />

                </div>

                <div className="rul-meta">

                  <span>
                    Projection:{' '}
                    {
                      telemetry.rul_projection_status
                    }
                  </span>

                  <span>
                    Status:{' '}
                    {telemetry.rul_status}
                  </span>

                </div>

              </div>

              <div className="metrics-list">

                <MetricRow
                  label="Degradation Index"
                  value={telemetry.degradation_index.toFixed(
                    4
                  )}
                  isDark={isDark}
                />

                <MetricRow
                  label="Actual EGT"
                  value={`${telemetry.actual_egt.toFixed(
                    1
                  )} °C`}
                  accent="warning"
                  isDark={isDark}
                />

                <MetricRow
                  label="Expected EGT (Twin)"
                  value={`${telemetry.expected_egt.toFixed(
                    1
                  )} °C`}
                  accent="cyan"
                  isDark={isDark}
                />

                <MetricRow
                  label="Residual Deviation"
                  value={`${telemetry.egt_residual.toFixed(
                    2
                  )} °C`}
                  accent="critical"
                  isDark={isDark}
                />

              </div>

              <div className="card-footer">

                <span>
                  SOURCE:{' '}
                  {telemetry.source_dataset}
                </span>

                <span>
                  RPM:{' '}
                  {telemetry.rpm.toFixed(
                    0
                  )}
                </span>

              </div>

            </section>

            {/* =================================================
                CHART
            ================================================= */}

            <section
              className={`dashboard-card ${
                isDark
                  ? 'card-dark'
                  : 'card-light'
              } reveal-section`}
            >

              <div className="card-header">

                <h2
                  className={
                    isDark
                      ? 'card-title-dark'
                      : 'card-title-light'
                  }
                >
                  <Activity />

                  THERMAL RESIDUAL DRIFT
                </h2>

                <Crosshair
                  className={
                    isDark
                      ? 'text-muted-dark'
                      : 'text-muted-light'
                  }
                />

              </div>

              <div className="chart-container">

                <ResponsiveContainer
                  width="100%"
                  height="100%"
                >

                  <LineChart
                    data={history}
                  >

                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke={
                        isDark
                          ? '#243449'
                          : '#E2E8F0'
                      }
                      opacity={0.5}
                    />

                    <XAxis
                      dataKey="time"
                      stroke={
                        isDark
                          ? '#64748B'
                          : '#94A3B8'
                      }
                      fontSize={9}
                    />

                    <YAxis
                      stroke={
                        isDark
                          ? '#64748B'
                          : '#94A3B8'
                      }
                      fontSize={9}
                    />

                    <Tooltip
                      contentStyle={{
                        backgroundColor:
                          isDark
                            ? '#070B14'
                            : '#FFFFFF',

                        borderColor:
                          isDark
                            ? '#243449'
                            : '#CBD5E1',

                        borderRadius:
                          '6px',

                        fontSize:
                          '11px',

                        color:
                          isDark
                            ? '#E8F1F8'
                            : '#0F172A',
                      }}
                    />

                    <Line
                      type="monotone"
                      dataKey="actual"
                      stroke={
                        isDark
                          ? '#F59E0B'
                          : '#D97706'
                      }
                      name="Actual EGT"
                      strokeWidth={2}
                      dot={false}
                      animationDuration={
                        1000
                      }
                    />

                    <Line
                      type="monotone"
                      dataKey="expected"
                      stroke={
                        isDark
                          ? '#00D9FF'
                          : '#0077B6'
                      }
                      name="Expected EGT"
                      strokeWidth={2}
                      dot={false}
                      animationDuration={
                        1200
                      }
                    />

                  </LineChart>

                </ResponsiveContainer>

              </div>

              <p className="card-description">
                Real-time thermal residual
                tracking against Digital Twin
                expectations.
              </p>

            </section>

            {/* =================================================
                AI AGENT
            ================================================= */}

            <section
              className={`dashboard-card ${
                isDark
                  ? 'card-dark'
                  : 'card-light'
              } reveal-section`}
            >

              <div className="card-header">

                <h2
                  className={
                    isDark
                      ? 'card-title-dark'
                      : 'card-title-light'
                  }
                >
                  <Wrench />

                  LANGGRAPH MAINTENANCE ADVISORY
                </h2>

                <Cpu
                  className={
                    isDark
                      ? 'text-muted-dark'
                      : 'text-muted-light'
                  }
                />

              </div>

              {agentOutput?.safety_judge && (
                <div
                  className={`safety-box ${
                    agentOutput
                      .safety_judge
                      .is_grounded_in_sop
                      ? 'safety-success'
                      : 'safety-critical'
                  }`}
                >

                  <div className="safety-heading">

                    <ShieldCheck />

                    LLM SAFETY JUDGE:

                    {agentOutput
                      .safety_judge
                      .is_grounded_in_sop
                      ? ' VERIFIED GROUNDED'
                      : ' UNGROUNDED / REJECTED'}

                  </div>

                  <p>
                    {
                      agentOutput
                        .safety_judge
                        .justification
                    }
                  </p>

                </div>
              )}

              <div
                className={`agent-output ${
                  isDark
                    ? 'output-dark'
                    : 'output-light'
                }`}
              >

                {agentOutput
                  ?.recommended_action ||
                  agentOutput
                    ?.formatted_report ||
                  'System nominal. Monitoring telemetry...'}

              </div>

              <div className="card-footer">

                <span>
                  GRAPH ITERATIONS:{' '}
                  {agentOutput?.iterations ||
                    1}{' '}
                  PASS
                </span>

                <span>
                  TARGET: GROUND CONTROL STATION
                </span>

              </div>

            </section>

          </div>
        )}

        {/* =================================================
            FOOTER
        ================================================= */}

        <footer className="system-footer">

          <div>

            <CircleDot className="footer-pulse" />

            AERIS SYSTEM

          </div>

          <span>
            REAL-TIME ENGINE INTELLIGENCE PLATFORM
          </span>

          <span>
            FRAME {frameIndex}
          </span>

        </footer>

      </main>
    </div>
  );
}

/* =========================================================
   PIPELINE NODE
========================================================= */

function PipelineNode({
  icon,
  text,
}) {
  return (
    <div className="pipeline-node">
      {icon}
      <span>{text}</span>
    </div>
  );
}

/* =========================================================
   PIPELINE LINE
========================================================= */

function PipelineLine() {
  return (
    <div className="pipeline-line">
      <span className="pipeline-pulse" />
    </div>
  );
}

/* =========================================================
   METRIC ROW
========================================================= */

function MetricRow({
  label,
  value,
  accent,
  isDark,
}) {
  const accentClass =
    accent === 'warning'
      ? isDark
        ? 'metric-warning-dark'
        : 'metric-warning-light'
      : accent === 'cyan'
      ? isDark
        ? 'metric-cyan-dark'
        : 'metric-cyan-light'
      : accent === 'critical'
      ? isDark
        ? 'metric-critical-dark'
        : 'metric-critical-light'
      : '';

  return (
    <div
      className={`metric-row ${
        isDark
          ? 'metric-row-dark'
          : 'metric-row-light'
      }`}
    >

      <span>{label}</span>

      <strong className={accentClass}>
        {value}
      </strong>

    </div>
  );
}