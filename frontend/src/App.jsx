
import { useEffect, useState } from "react";

import {
  getHealth,
  getModelInfo,
  predictCSV,
  predictJSON,
  predictDemo,
  templateURL,
  downloadReport,
} from "./api";

import "./App.css";

const MODALITIES = [
  { key: "rna", name: "RNA Expression", raw: 19485, processed: 100 },
  { key: "mut", name: "Somatic Mutation", raw: 13319, processed: 50 },
  { key: "mirna", name: "MicroRNA", raw: 1553, processed: 50 },
  { key: "protein", name: "Protein Expression", raw: 223, processed: 50 },
];

const STAGES = ["Stage I", "Stage II", "Stage III"];

const DISCLAIMER =
  "Research prototype only. Not intended for clinical diagnosis, cancer staging, treatment selection or medical decisions.";

function percentage(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function App() {
  const [health, setHealth] = useState("checking");
  const [modelInfo, setModelInfo] = useState(null);

  const [inputMode, setInputMode] = useState("csv");
  const [csvFile, setCsvFile] = useState(null);
  const [jsonText, setJsonText] = useState("");

  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function checkConnection() {
    setHealth("checking");

    try {
      const data = await getHealth();

      if (data.status !== "healthy") {
        throw new Error("Backend not ready.");
      }

      setHealth("connected");

      try {
        setModelInfo(await getModelInfo());
      } catch {
        setModelInfo(null);
      }
    } catch {
      setHealth("offline");
      setModelInfo(null);
    }
  }

  useEffect(() => {
    let active = true;

    async function initialize() {
      try {
        const data = await getHealth();

        if (!active) return;

        setHealth(
          data.status === "healthy"
            ? "connected"
            : "offline"
        );

        const info = await getModelInfo();

        if (active) setModelInfo(info);
      } catch {
        if (active) setHealth("offline");
      }
    }

    initialize();

    return () => {
      active = false;
    };
  }, []);

  function changeMode(mode) {
    setInputMode(mode);
    setError("");
    setReport(null);
  }

  function selectCSV(event) {
    setError("");
    setReport(null);

    const file = event.target.files?.[0];

    if (!file) {
      setCsvFile(null);
      return;
    }

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a CSV file.");
      setCsvFile(null);
      event.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("CSV file must not exceed 10 MiB.");
      setCsvFile(null);
      event.target.value = "";
      return;
    }

    setCsvFile(file);
  }

  async function selectJSON(event) {
    const file = event.target.files?.[0];

    if (!file) return;

    setError("");
    setReport(null);

    if (file.size > 1024 * 1024) {
      setError("JSON file must not exceed 1 MiB.");
      return;
    }

    try {
      setJsonText(await file.text());
    } catch {
      setError("Unable to read the JSON file.");
    }
  }

  function validateJSON() {
    let data;

    try {
      data = JSON.parse(jsonText);
    } catch {
      throw new Error("Enter valid JSON molecular data.");
    }

    if (
      !data ||
      typeof data !== "object" ||
      Array.isArray(data)
    ) {
      throw new Error("JSON input must be an object.");
    }

    if (Object.keys(data).length !== 4) {
      throw new Error(
        "JSON must contain exactly four molecular modalities."
      );
    }

    for (const modality of MODALITIES) {
      const values = data[modality.key];

      if (
        !Array.isArray(values) ||
        values.length !== modality.processed
      ) {
        throw new Error(
          `${modality.key} requires exactly ${modality.processed} values.`
        );
      }

      if (
        values.some(
          (value) =>
            typeof value !== "number" ||
            !Number.isFinite(value)
        )
      ) {
        throw new Error(
          `${modality.key} contains invalid numerical values.`
        );
      }
    }

    return data;
  }

  async function generatePrediction() {
    if (busy) return;

    setError("");
    setReport(null);
    setBusy(true);

    try {
      let result;

      if (inputMode === "csv") {
        if (!csvFile) {
          throw new Error("Select a molecular CSV file first.");
        }

        result = await predictCSV(csvFile);
      } else if (inputMode === "json") {
        result = await predictJSON(validateJSON());
      } else {
        result = await predictDemo();
      }

      setReport(result);
    } catch (err) {
      setError(err.message || "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  function resetInput() {
    setCsvFile(null);
    setJsonText("");
    setReport(null);
    setError("");

    const csvInput = document.getElementById("csv-file");
    const jsonInput = document.getElementById("json-file");

    if (csvInput) csvInput.value = "";
    if (jsonInput) jsonInput.value = "";
  }

  const metrics = modelInfo?.research_evaluation;

  return (
    <div className="application">
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-icon">O</div>
            <div>
              <h1>OncoVista</h1>
              <span>Multi-Omics Research Platform</span>
            </div>
          </div>

          <button
            className={`connection ${health}`}
            onClick={checkConnection}
            disabled={health === "checking" || busy}
          >
            <span className="status-dot" />
            {health === "connected"
              ? "Backend connected"
              : health === "checking"
                ? "Connecting..."
                : "Backend offline — Retry"}
          </button>
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <span className="eyebrow">
            COMPUTATIONAL ONCOLOGY
          </span>

          <h2>Breast Cancer Stage Prediction</h2>

          <p>
            Integrated multi-omics analysis using a
            multi-view graph convolutional neural network.
          </p>
        </section>

        <div className="research-notice">
          <strong>Research use only</strong>
          <p>{DISCLAIMER}</p>
        </div>

        <section className="overview-grid">
          <div className="overview-card">
            <span>Reference patients</span>
            <strong>291</strong>
            <small>Training graph</small>
          </div>

          <div className="overview-card">
            <span>Raw molecular features</span>
            <strong>34,580</strong>
            <small>Four molecular modalities</small>
          </div>

          <div className="overview-card">
            <span>Selected features</span>
            <strong>250</strong>
            <small>Model input dimensions</small>
          </div>

          <div className="overview-card">
            <span>Supported stages</span>
            <strong>3</strong>
            <small>Stage I, II and III</small>
          </div>
        </section>

        <div className="dashboard-grid">
          <section className="panel input-panel">
            <div className="panel-heading">
              <span className="section-number">01</span>
              <div>
                <h3>Molecular Data Input</h3>
                <p>Select an input method.</p>
              </div>
            </div>

            <div className="tabs">
              {[
                ["csv", "CSV Upload"],
                ["json", "JSON Input"],
                ["demo", "Demo Patient"],
              ].map(([mode, label]) => (
                <button
                  key={mode}
                  className={inputMode === mode ? "active" : ""}
                  onClick={() => changeMode(mode)}
                  disabled={busy}
                  aria-pressed={inputMode === mode}
                >
                  {label}
                </button>
              ))}
            </div>

            {inputMode === "csv" && (
              <div className="input-content">
                <label className="upload-zone" htmlFor="csv-file">
                  <span className="upload-symbol">↑</span>

                  <strong>
                    {csvFile
                      ? csvFile.name
                      : "Choose molecular CSV file"}
                  </strong>

                  <span>
                    {csvFile
                      ? `${(csvFile.size / 1024).toFixed(2)} KB`
                      : "34,580 features · Maximum 10 MiB"}
                  </span>

                  <input
                    id="csv-file"
                    type="file"
                    accept=".csv"
                    onChange={selectCSV}
                    disabled={busy}
                  />
                </label>

                <p className="helper">
                  Upload one patient with the original
                  molecular feature names and compatible
                  measurement representation.
                </p>

                <a
                  className="text-link"
                  href={templateURL("csv")}
                >
                  Download CSV template
                </a>
              </div>
            )}

            {inputMode === "json" && (
              <div className="input-content">
                <label htmlFor="json-file">
                  Upload preprocessed JSON
                </label>

                <input
                  id="json-file"
                  className="file-input"
                  type="file"
                  accept=".json"
                  onChange={selectJSON}
                  disabled={busy}
                />

                <label htmlFor="json-text">
                  Or paste molecular JSON
                </label>

                <textarea
                  id="json-text"
                  value={jsonText}
                  onChange={(event) => {
                    setJsonText(event.target.value);
                    setReport(null);
                    setError("");
                  }}
                  placeholder='{"rna": [...], "mut": [...], "mirna": [...], "protein": [...]}'
                  disabled={busy}
                  rows={8}
                />

                <p className="helper">
                  Requires 250 correctly preprocessed
                  numerical features, not raw measurements.
                </p>

                <a
                  className="text-link"
                  href={templateURL("json")}
                >
                  Download JSON template
                </a>
              </div>
            )}

            {inputMode === "demo" && (
              <div className="demo-box">
                <span className="demo-label">
                  SYNTHETIC DATA
                </span>

                <h4>Demonstration patient</h4>

                <p>
                  Run the trained model using 250 synthetic
                  zero-valued preprocessed features.
                  No patient file is required.
                </p>

                <p>
                  This demonstrates software functionality,
                  not clinical performance.
                </p>
              </div>
            )}

            {error && (
              <div className="error-message" role="alert">
                {error}
              </div>
            )}

            <div className="actions">
              <button
                className="primary-button"
                onClick={generatePrediction}
                disabled={busy || health !== "connected"}
              >
                {busy
                  ? "Processing molecular data..."
                  : "Generate Prediction"}
              </button>

              <button
                className="secondary-button"
                onClick={resetInput}
                disabled={busy}
              >
                Reset
              </button>
            </div>

            {busy && (
              <p className="helper" role="status">
                Running CPU inference. Please wait.
              </p>
            )}
          </section>

          <section className="panel result-panel">
            <div className="panel-heading">
              <span className="section-number">02</span>
              <div>
                <h3>Prediction Results</h3>
                <p>Research model output</p>
              </div>
            </div>

            {!report ? (
              <div className="empty-result">
                <div className="empty-icon">◎</div>

                <h4>
                  {busy
                    ? "Generating prediction"
                    : "No prediction generated"}
                </h4>

                <p>
                  {busy
                    ? "The backend is processing your request."
                    : "Submit molecular data or run the synthetic demo to view results."}
                </p>
              </div>
            ) : (
              <div className="report-content" aria-live="polite">
                <div className="result-highlight">
                  <span>Predicted stage</span>
                  <h2>{report.prediction.predicted_stage}</h2>

                  <p>
                    Maximum model score:{" "}
                    <strong>
                      {percentage(
                        report.prediction.maximum_score
                      )}
                    </strong>
                  </p>
                </div>

                <div className="score-list">
                  {STAGES.map((stage) => {
                    const score =
                      report.prediction.stage_scores[stage];

                    return (
                      <div className="score-row" key={stage}>
                        <div className="score-heading">
                          <span>{stage}</span>
                          <strong>{percentage(score)}</strong>
                        </div>

                        <div
                          className="score-track"
                          role="meter"
                          aria-label={`${stage} model score`}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={score * 100}
                        >
                          <div
                            className={
                              stage ===
                              report.prediction.predicted_stage
                                ? "score-fill selected"
                                : "score-fill"
                            }
                            style={{ width: `${score * 100}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <p className="helper">
                  These scores are uncalibrated model outputs,
                  not clinical probabilities.
                </p>

                <div className="report-meta">
                  <span>Input type</span>
                  <strong>
                    {report.input_type.replaceAll("_", " ")}
                  </strong>

                  <span>Model</span>
                  <strong>{report.model.name}</strong>

                  <span>Generated</span>
                  <strong>
                    {new Date(
                      report.generated_at
                    ).toLocaleString()}
                  </strong>
                </div>

                <div className="report-actions">
                  <button
                    className="primary-button"
                    onClick={() => downloadReport(report)}
                  >
                    Download JSON Report
                  </button>

                  <button
                    className="secondary-button"
                    onClick={() => window.print()}
                  >
                    Print / Save PDF
                  </button>
                </div>
              </div>
            )}
          </section>
        </div>

        <section className="panel molecular-panel">
          <div className="panel-heading">
            <span className="section-number">03</span>
            <div>
              <h3>Molecular Feature Summary</h3>
              <p>Multi-view model input architecture</p>
            </div>
          </div>

          <div className="modality-grid">
            {MODALITIES.map((modality) => (
              <div className="modality-card" key={modality.key}>
                <span className="modality-name">
                  {modality.name}
                </span>

                <div className="feature-flow">
                  <strong>
                    {modality.raw.toLocaleString()}
                  </strong>
                  <span>→</span>
                  <strong>{modality.processed}</strong>
                </div>

                <small>Raw → Selected features</small>

                {report && (
                  <span className="feature-status">
                    {report.molecular_summary.modalities[
                      modality.key
                    ]?.all_values_finite
                      ? "Validated model input"
                      : "Invalid model input"}
                  </span>
                )}
              </div>
            ))}
          </div>
        </section>

        <section className="panel model-panel">
          <div className="panel-heading">
            <span className="section-number">04</span>
            <div>
              <h3>Research Model Performance</h3>
              <p>Held-out batch evaluation — 91 patients</p>
            </div>
          </div>

          {metrics ? (
            <div className="metrics-grid">
              <div>
                <span>Accuracy</span>
                <strong>{percentage(metrics.accuracy)}</strong>
              </div>

              <div>
                <span>Balanced accuracy</span>
                <strong>
                  {percentage(metrics.balanced_accuracy)}
                </strong>
              </div>

              <div>
                <span>Macro F1</span>
                <strong>{percentage(metrics.macro_f1)}</strong>
              </div>

              <div>
                <span>Stage I recall</span>
                <strong>
                  {percentage(metrics.stage_i_recall)}
                </strong>
              </div>
            </div>
          ) : (
            <p className="helper">
              Connect the backend to retrieve research metrics.
            </p>
          )}

          <div className="limitations">
            <h4>Model limitations</h4>

            <ul>
              {(report?.limitations ||
                modelInfo?.limitations ||
                [
                  "Only Stage I, II and III are supported.",
                  "Stage IV is not supported.",
                  "External clinical validation has not been performed.",
                ]).map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        </section>
      </main>

      <footer className="footer">
        <strong>OncoVista</strong>
        <span>
          Multi-Omics Breast Cancer Research · Version 1.0
        </span>
        <p>{report?.disclaimer || DISCLAIMER}</p>
      </footer>
    </div>
  );
}

export default App;
