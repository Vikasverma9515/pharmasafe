"use client";

import { useEffect, useState, useMemo } from "react";

interface Drilldown {
  review_id: number;
  rating: number;
  context_text: string;
  distance: number;
  same_sentence: boolean;
  confidence: number;
}

interface Signal {
  drug_name: string;
  event_term: string;
  mention_count: number;
  max_confidence: number;
  avg_confidence: number;
  faers_known: boolean;
  faers_report_count: number;
  drilldowns: Drilldown[];
}

interface ClassifierMetrics {
  model: string;
  trained: boolean;
  train_size?: number;
  holdout_size?: number;
  holdout_accuracy?: number | null;
  holdout_roc_auc?: number | null;
  holdout_f1?: number | null;
}

interface Stats {
  total_reviews: number;
  total_pairs: number;
  total_high_confidence_pairs: number;
  pct_known: number;
  pct_novel: number;
  classifier_metrics?: ClassifierMetrics;
}

export default function DashboardPage() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [signals, setSignals] = useState<Signal[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [faersFilter, setFaersFilter] = useState<"all" | "known" | "novel">("all");
  const [expandedRow, setExpandedRow] = useState<string | null>(null);

  useEffect(() => {
    async function fetchData() {
      try {
        const [sr, sig] = await Promise.all([
          fetch("/data/stats.json"),
          fetch("/data/signals.json"),
        ]);
        if (!sr.ok || !sig.ok) throw new Error("Run the pipeline first.");
        setStats(await sr.json());
        setSignals(await sig.json());
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : "Failed to load data.");
      } finally {
        setLoading(false);
      }
    }
    fetchData();
  }, []);

  const filtered = useMemo(() => {
    let items = signals.filter(
      (s) =>
        search === "" ||
        s.drug_name.toLowerCase().includes(search.toLowerCase()) ||
        s.event_term.toLowerCase().includes(search.toLowerCase())
    );
    if (faersFilter === "known") items = items.filter((s) => s.faers_known);
    if (faersFilter === "novel") items = items.filter((s) => !s.faers_known);
    return [...items].sort((a, b) => b.max_confidence - a.max_confidence);
  }, [signals, search, faersFilter]);

  const topPairs = useMemo(() => {
    return [...signals]
      .sort((a, b) => b.mention_count - a.mention_count)
      .slice(0, 10);
  }, [signals]);

  if (loading) {
    return (
      <div style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center", background: "#fafafa", fontFamily: "Inter, -apple-system, sans-serif" }}>
        <p style={{ color: "#999", fontSize: 14 }}>Loading data…</p>
      </div>
    );
  }

  if (error || !stats) {
    return (
      <div style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center", background: "#fafafa", fontFamily: "Inter, -apple-system, sans-serif", flexDirection: "column", gap: 12 }}>
        <p style={{ color: "#333", fontSize: 16, fontWeight: 600 }}>Pipeline data not found</p>
        <p style={{ color: "#999", fontSize: 13 }}>Run <code>python src/pipeline.py --sample-size 500</code> then refresh.</p>
      </div>
    );
  }

  return (
    <div style={{ minHeight: "100vh", background: "#fafafa", fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, sans-serif", color: "#111" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: #fafafa; }
        input { font-family: inherit; }
        button { font-family: inherit; cursor: pointer; }
        ::selection { background: rgba(0,0,0,0.08); }
        .row-hover:hover { background: #f5f5f5 !important; }
      `}</style>

      {/* ── Top nav ── */}
      <div style={{ borderBottom: "1px solid #e8e8e8", background: "#fff", padding: "0 48px", display: "flex", alignItems: "center", height: 56 }}>
        <span style={{ fontSize: 15, fontWeight: 700, letterSpacing: "-0.3px" }}>PharmaSafe</span>
        <span style={{ marginLeft: 8, fontSize: 12, color: "#999", fontWeight: 400 }}>Drug Safety Signal Intelligence</span>
      </div>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "48px 24px" }}>

        {/* ── Hero explanation ── */}
        <div style={{ marginBottom: 48 }}>
          <h1 style={{ fontSize: 28, fontWeight: 700, letterSpacing: "-0.5px", marginBottom: 12, lineHeight: 1.3 }}>
            Automated Drug Safety Monitoring
          </h1>
          <p style={{ fontSize: 15, color: "#555", lineHeight: 1.8, maxWidth: 680 }}>
            This system reads real patient reviews from Drugs.com, automatically identifies which drug and side effect each person is describing,
            scores the relationship using machine learning, and cross-checks it against the FDA's official adverse event database (FAERS).
            The goal: surface drug safety signals that may not yet be officially documented.
          </p>
        </div>

        {/* ── Disclaimer ── */}
        <div style={{
          marginBottom: 40, padding: "14px 18px", background: "#fff8ec",
          border: "1px solid #f0dfb8", borderRadius: 10, display: "flex", gap: 12,
        }}>
          <span style={{ fontSize: 16 }}>⚠️</span>
          <p style={{ fontSize: 12.5, color: "#7a5c1e", lineHeight: 1.7 }}>
            <strong>Research prototype — not a clinical or regulatory tool.</strong> Signals come from
            unstructured, patient-written reviews (not clinical records) via dictionary-based NER.
            Confidence scores come from a classifier trained with <em>weak supervision</em> (star rating as a
            proxy label, not a ground-truth adverse-event annotation). &quot;Novel&quot; means &quot;not found in this
            FAERS query&quot;, not medically confirmed. Every signal here is meant for human review, not as a
            diagnostic or safety claim.
          </p>
        </div>

        {/* ── How it works — 6 steps ── */}
        <div style={{ marginBottom: 52 }}>
          <h2 style={{ fontSize: 13, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase", color: "#999", marginBottom: 20 }}>
            How It Works — 6 Automated Stages
          </h2>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(6, 1fr)", gap: 1, background: "#e8e8e8", border: "1px solid #e8e8e8", borderRadius: 10, overflow: "hidden" }}>
            {[
              { step: "1", title: "Ingest", desc: "Download & clean 200k patient drug reviews from UCI/Drugs.com" },
              { step: "2", title: "Drug NER", desc: "Scan each review to identify drug name mentions (e.g. 'Metformin')" },
              { step: "3", title: "Event NER", desc: "Identify adverse event mentions (e.g. 'nausea', 'headache')" },
              { step: "4", title: "Relation Linking", desc: "Pair drugs with side effects mentioned in the same sentence" },
              { step: "5", title: "ML Scoring", desc: "TF-IDF + Logistic Regression rates how likely each pair is genuine" },
              { step: "6", title: "FDA Cross-check", desc: "Query openFDA to see if each signal is already in FAERS" },
            ].map((s) => (
              <div key={s.step} style={{ background: "#fff", padding: "20px 16px" }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: "#bbb", marginBottom: 6, letterSpacing: "0.05em" }}>
                  STEP {s.step}
                </div>
                <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6, color: "#111" }}>{s.title}</div>
                <div style={{ fontSize: 12, color: "#777", lineHeight: 1.6 }}>{s.desc}</div>
              </div>
            ))}
          </div>
        </div>

        {/* ── Stat cards ── */}
        <div style={{ marginBottom: 48 }}>
          <h2 style={{ fontSize: 13, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase", color: "#999", marginBottom: 20 }}>
            Pipeline Results — {stats.total_reviews.toLocaleString()} Reviews Analyzed
          </h2>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 16 }}>
            {[
              {
                value: stats.total_pairs,
                label: "Drug-Event Signals Found",
                sub: "unique drug + side-effect pairs extracted from reviews",
              },
              {
                value: stats.total_high_confidence_pairs,
                label: "High-Confidence Signals",
                sub: "pairs where the ML model scored ≥ 40% confidence",
              },
              {
                value: `${stats.pct_known}%`,
                label: "Validated in FDA FAERS",
                sub: "high-confidence signals confirmed in the FDA's database",
              },
              {
                value: `${stats.pct_novel}%`,
                label: "Novel / Unconfirmed",
                sub: "signals not yet found in the FDA database — worth investigating",
              },
            ].map((c) => (
              <div
                key={c.label}
                style={{ background: "#fff", border: "1px solid #e8e8e8", borderRadius: 10, padding: "22px 20px" }}
              >
                <div style={{ fontSize: 30, fontWeight: 700, letterSpacing: "-1px", color: "#111", lineHeight: 1 }}>
                  {c.value}
                </div>
                <div style={{ fontSize: 13, fontWeight: 600, color: "#333", margin: "8px 0 4px" }}>{c.label}</div>
                <div style={{ fontSize: 12, color: "#999", lineHeight: 1.5 }}>{c.sub}</div>
              </div>
            ))}
          </div>
        </div>

        {/* ── ML classifier quality ── */}
        {stats.classifier_metrics?.trained && stats.classifier_metrics.holdout_accuracy != null && (
          <div style={{ marginBottom: 48 }}>
            <h2 style={{ fontSize: 13, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase", color: "#999", marginBottom: 6 }}>
              Classifier Quality — Held-Out Evaluation
            </h2>
            <p style={{ fontSize: 12, color: "#aaa", marginBottom: 16 }}>
              TF-IDF + Logistic Regression, trained on weak labels from star rating. Metrics below are
              computed on a 20% stratified split the model never trained on — not training-set numbers.
            </p>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 16 }}>
              {[
                { value: `${(stats.classifier_metrics.holdout_accuracy! * 100).toFixed(1)}%`, label: "Holdout Accuracy" },
                { value: stats.classifier_metrics.holdout_roc_auc!.toFixed(3), label: "Holdout ROC-AUC" },
                { value: stats.classifier_metrics.holdout_f1!.toFixed(3), label: "Holdout F1" },
                { value: `${stats.classifier_metrics.train_size} / ${stats.classifier_metrics.holdout_size}`, label: "Train / Holdout N" },
              ].map((c) => (
                <div key={c.label} style={{ background: "#fff", border: "1px solid #e8e8e8", borderRadius: 10, padding: "18px 20px" }}>
                  <div style={{ fontSize: 24, fontWeight: 700, color: "#111" }}>{c.value}</div>
                  <div style={{ fontSize: 12, color: "#999", marginTop: 4 }}>{c.label}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ── Top 10 bar chart ── */}
        {topPairs.length > 0 && (
          <div style={{ marginBottom: 48 }}>
            <h2 style={{ fontSize: 13, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase", color: "#999", marginBottom: 16 }}>
              Top 10 Drug–Event Pairs by Review Frequency
            </h2>
            <div style={{ background: "#fff", border: "1px solid #e8e8e8", borderRadius: 10, padding: "20px 24px", display: "flex", flexDirection: "column", gap: 10 }}>
              {topPairs.map((s) => {
                const max = topPairs[0].mention_count;
                const pct = Math.max(4, Math.round((s.mention_count / max) * 100));
                return (
                  <div key={`${s.drug_name}__${s.event_term}`} style={{ display: "grid", gridTemplateColumns: "220px 1fr 50px", alignItems: "center", gap: 12 }}>
                    <span style={{ fontSize: 12.5, color: "#333", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                      {s.drug_name} → {s.event_term}
                    </span>
                    <div style={{ height: 10, background: "#f0f0f0", borderRadius: 5, overflow: "hidden" }}>
                      <div style={{ width: `${pct}%`, height: "100%", background: s.faers_known ? "#8fb8a8" : "#111" }} />
                    </div>
                    <span style={{ fontSize: 12, color: "#888", textAlign: "right" }}>{s.mention_count}</span>
                  </div>
                );
              })}
            </div>
            <p style={{ fontSize: 11, color: "#bbb", marginTop: 10 }}>
              Bar color: <span style={{ color: "#111" }}>■</span> novel signal &nbsp;
              <span style={{ color: "#8fb8a8" }}>■</span> known in FAERS
            </p>
          </div>
        )}

        {/* ── Signals table ── */}
        <div>
          <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", marginBottom: 16, flexWrap: "wrap", gap: 12 }}>
            <div>
              <h2 style={{ fontSize: 13, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase", color: "#999", marginBottom: 4 }}>
                Extracted Signals
              </h2>
              <p style={{ fontSize: 12, color: "#aaa" }}>
                Click any row to see the exact patient sentence where the signal was found.
              </p>
            </div>
            <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
              {/* Search */}
              <input
                id="signal-search"
                type="text"
                placeholder="Search drug or side effect…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                style={{
                  border: "1px solid #e0e0e0",
                  borderRadius: 7,
                  padding: "8px 13px",
                  fontSize: 13,
                  color: "#333",
                  background: "#fff",
                  outline: "none",
                  width: 220,
                }}
              />
              {/* Filter tabs */}
              <div style={{ display: "flex", border: "1px solid #e0e0e0", borderRadius: 7, overflow: "hidden", background: "#fff" }}>
                {(["all", "known", "novel"] as const).map((f) => (
                  <button
                    key={f}
                    id={`filter-${f}`}
                    onClick={() => setFaersFilter(f)}
                    style={{
                      padding: "8px 14px",
                      fontSize: 12,
                      fontWeight: faersFilter === f ? 600 : 400,
                      background: faersFilter === f ? "#111" : "transparent",
                      color: faersFilter === f ? "#fff" : "#666",
                      border: "none",
                      borderRight: f !== "novel" ? "1px solid #e0e0e0" : "none",
                    }}
                  >
                    {f === "all" ? "All" : f === "known" ? "In FAERS" : "Novel"}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Table */}
          <div style={{ background: "#fff", border: "1px solid #e8e8e8", borderRadius: 10, overflow: "hidden" }}>
            {/* Header */}
            <div style={{
              display: "grid",
              gridTemplateColumns: "170px 150px 70px 160px 1fr",
              padding: "11px 20px",
              background: "#fafafa",
              borderBottom: "1px solid #e8e8e8",
              fontSize: 11,
              fontWeight: 600,
              color: "#999",
              letterSpacing: "0.07em",
              textTransform: "uppercase",
            }}>
              <span>Drug</span>
              <span>Side Effect</span>
              <span>Reviews</span>
              <span>FDA Status</span>
              <span>ML Confidence</span>
            </div>

            {filtered.slice(0, 80).map((s) => {
              const key = `${s.drug_name}__${s.event_term}`;
              const isOpen = expandedRow === key;
              const pct = Math.round(s.max_confidence * 100);

              return (
                <div key={key} style={{ borderBottom: "1px solid #f0f0f0" }}>
                  {/* Row */}
                  <div
                    className="row-hover"
                    onClick={() => setExpandedRow(isOpen ? null : key)}
                    style={{
                      display: "grid",
                      gridTemplateColumns: "170px 150px 70px 160px 1fr",
                      padding: "13px 20px",
                      cursor: "pointer",
                      background: isOpen ? "#f8f8f8" : "#fff",
                      transition: "background 0.1s",
                      alignItems: "center",
                    }}
                  >
                    <span style={{ fontSize: 13, fontWeight: 600, color: "#111" }}>{s.drug_name}</span>
                    <span style={{ fontSize: 13, color: "#444" }}>{s.event_term}</span>
                    <span style={{ fontSize: 13, color: "#888" }}>{s.mention_count}</span>
                    <span>
                      {s.faers_known ? (
                        <span style={{ fontSize: 11, background: "#f0f0f0", color: "#444", padding: "3px 9px", borderRadius: 20, fontWeight: 500 }}>
                          ✓ In FAERS ({s.faers_report_count.toLocaleString()})
                        </span>
                      ) : (
                        <span style={{ fontSize: 11, background: "#111", color: "#fff", padding: "3px 9px", borderRadius: 20, fontWeight: 500 }}>
                          Novel signal
                        </span>
                      )}
                    </span>
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <div style={{ flex: 1, height: 4, background: "#f0f0f0", borderRadius: 2, overflow: "hidden" }}>
                        <div style={{ width: `${pct}%`, height: "100%", background: "#111", borderRadius: 2 }} />
                      </div>
                      <span style={{ fontSize: 12, color: "#888", minWidth: 32, textAlign: "right" }}>{pct}%</span>
                      <span style={{ fontSize: 11, color: "#ccc" }}>{isOpen ? "▲" : "▼"}</span>
                    </div>
                  </div>

                  {/* Drilldown */}
                  {isOpen && (
                    <div style={{ background: "#fafafa", borderTop: "1px solid #f0f0f0", padding: "16px 20px 18px" }}>
                      <p style={{ fontSize: 11, color: "#bbb", marginBottom: 12, textTransform: "uppercase", letterSpacing: "0.08em", fontWeight: 600 }}>
                        Source review sentences — where this signal was found
                      </p>
                      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                        {s.drilldowns.slice(0, 4).map((d) => (
                          <div
                            key={d.review_id}
                            style={{
                              background: "#fff",
                              border: "1px solid #ebebeb",
                              borderRadius: 8,
                              padding: "12px 16px",
                            }}
                          >
                            <p style={{ fontSize: 13, color: "#333", lineHeight: 1.7, fontStyle: "italic", marginBottom: 8 }}>
                              "…{d.context_text}…"
                            </p>
                            <div style={{ display: "flex", gap: 20, fontSize: 11, color: "#bbb" }}>
                              <span>Patient rating: {d.rating}/10</span>
                              <span>Model confidence: {Math.round(d.confidence * 100)}%</span>
                              <span>Same sentence: {d.same_sentence ? "Yes" : "No"}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}

            {filtered.length === 0 && (
              <div style={{ padding: "48px 20px", textAlign: "center", color: "#bbb", fontSize: 13 }}>
                No signals match your search.
              </div>
            )}
          </div>

          <p style={{ fontSize: 12, color: "#bbb", marginTop: 12, textAlign: "right" }}>
            Showing {Math.min(filtered.length, 80)} of {filtered.length} signals · sorted by ML confidence
          </p>
        </div>

        {/* ── Tech stack footer ── */}
        <div style={{ marginTop: 64, paddingTop: 28, borderTop: "1px solid #e8e8e8" }}>
          <p style={{ fontSize: 11, color: "#bbb", textTransform: "uppercase", letterSpacing: "0.1em", fontWeight: 600, marginBottom: 16 }}>
            Technical Stack
          </p>
          <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
            {[
              ["Dataset", "UCI Drugs.com — 200k patient reviews (TSV)"],
              ["NER", "Dictionary & regex-based entity extraction"],
              ["ML Model", "TF-IDF vectorizer + Logistic Regression (scikit-learn)"],
              ["FDA Validation", "openFDA FAERS REST API with local caching"],
              ["Pipeline", "Python · pandas · pyarrow · 6-stage orchestrator"],
              ["Frontend", "Next.js 16 · React 19 · eve framework"],
            ].map(([k, v]) => (
              <div key={k}>
                <span style={{ fontSize: 12, fontWeight: 600, color: "#555" }}>{k}: </span>
                <span style={{ fontSize: 12, color: "#999" }}>{v}</span>
              </div>
            ))}
          </div>
          <p style={{ marginTop: 28, fontSize: 12, color: "#ccc" }}>
            PharmaSafe NLP · Built with the eve framework · Data: UCI / Drugs.com + openFDA
          </p>
        </div>

      </div>
    </div>
  );
}
