import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Panel } from '../components/common/Panel';
import { SourceTag } from '../components/common/SourceTag';
import { useAuth } from '../hooks/useAuth';
import { describeApiError } from '../services/api';
import {
  EMPTY_FEATURES,
  validateFeatureValues,
  runDetection,
  type FeatureValues,
} from '../services/detectionService';
import type { PredictionResponse } from '../types';
import { FEATURES } from '../utils/constants';
import { formatDateTime, formatPercent, shortHash } from '../utils/format';

export function Detection() {
  const { canDetect, user } = useAuth();
  const [values, setValues] = useState<FeatureValues>({ ...EMPTY_FEATURES });
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ title: string; message: string } | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [uploadId, setUploadId] = useState<number | null>(null);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    const errors = validateFeatureValues(values);
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      setError({ title: 'Validation failed', message: 'Enter a finite, non-negative number for every feature.' });
      return;
    }
    setBusy(true);
    setError(null);
    setResult(null);
    setUploadId(null);
    try {
      const run = await runDetection(values);
      setUploadId(run.upload.id);
      setResult(run.prediction);
    } catch (cause) {
      setError(describeApiError(cause));
    } finally {
      setBusy(false);
    }
  }

  const probabilities = result?.class_probabilities
    ? Object.entries(result.class_probabilities).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="page-stack">
      <section className="notice-panel">
        <div>
          <strong>How this form reaches the backend</strong>
          <p>
            <code>POST /api/v1/predict</code> accepts an upload id, not raw features. The five values
            below are written to a one-row CSV, submitted to <code>POST /api/v1/upload/logs</code>,
            then classified through the real prediction endpoint. Each run creates real backend
            records; no sample traffic is generated.
          </p>
        </div>
        <SourceTag tone={canDetect ? 'actual' : 'missing'}>
          {canDetect ? 'Analyst / Admin access' : 'Viewer access'}
        </SourceTag>
      </section>

      {!canDetect ? (
        <div className="alert alert--warning">
          <strong>Detection is restricted</strong>
          <span>
            Signed in as {user?.role ?? 'unknown'}. Analyst or Admin role is required by the backend;
            Viewer accounts receive HTTP 403 from /api/v1/predict.
          </span>
        </div>
      ) : null}

      <div className="two-column detection-layout">
        <Panel
          title="Flow observation"
          subtitle="Five features in the exact trained model order"
        >
          <form className="feature-form" onSubmit={submit} noValidate>
            {FEATURES.map((feature, index) => (
              <label key={feature.key} className="field">
                <span className="field-head">
                  <span>
                    <code>{index + 1}</code> {feature.label}
                  </span>
                  <small>{feature.key}</small>
                </span>
                <input
                  type="number"
                  step="any"
                  min="0"
                  inputMode="decimal"
                  value={values[feature.key]}
                  placeholder={feature.hint}
                  aria-invalid={Boolean(fieldErrors[feature.key])}
                  onChange={(event) => {
                    setValues((current) => ({ ...current, [feature.key]: event.target.value }));
                    setFieldErrors((current) => ({ ...current, [feature.key]: '' }));
                  }}
                />
                {fieldErrors[feature.key] ? (
                  <small className="field-error">{fieldErrors[feature.key]}</small>
                ) : (
                  <small className="field-hint">{feature.hint}</small>
                )}
              </label>
            ))}
            <button type="submit" className="button button--primary" disabled={busy || !canDetect}>
              {busy ? 'Running detection…' : 'Run detection'}
            </button>
          </form>
        </Panel>

        <div className="page-stack">
          {error ? (
            <div className="alert alert--danger" role="alert">
              <strong>{error.title}</strong>
              <span>{error.message}</span>
              {error.title === 'Authentication required' ? (
                <Link className="inline-link" to="/login">Sign in again</Link>
              ) : null}
            </div>
          ) : null}

          {result ? (
            <>
              <Panel
                title="Prediction result"
                subtitle={`Prediction #${result.id} · upload #${uploadId ?? result.upload_id}`}
                action={<SourceTag tone="actual">Actual API response</SourceTag>}
              >
                <div className="result-summary">
                  <div>
                    <span>Predicted class</span>
                    <strong>{result.attack_type}</strong>
                  </div>
                  <div>
                    <span>Severity</span>
                    <strong className={`severity severity--${result.severity.toLowerCase()}`}>
                      {result.severity}
                    </strong>
                  </div>
                  <div>
                    <span>Confidence</span>
                    <strong>{formatPercent(result.confidence)}</strong>
                  </div>
                  <div>
                    <span>Method</span>
                    <strong>
                      {result.prediction_source === 'model' ? 'ML model' : 'Rules fallback'}
                    </strong>
                  </div>
                </div>
                <dl className="detail-list">
                  <div><dt>Model status</dt><dd>{result.model_status}</dd></div>
                  <div><dt>Model name</dt><dd>{result.model_name ?? 'unavailable'}</dd></div>
                  <div><dt>Model version</dt><dd>{result.model_version ?? 'unavailable'}</dd></div>
                  <div><dt>Artifact</dt><dd><code>{result.model_artifact ?? 'unavailable'}</code></dd></div>
                  <div><dt>Artifact SHA-256</dt><dd><code title={result.model_sha256 ?? ''}>{shortHash(result.model_sha256)}</code></dd></div>
                  <div><dt>Records analysed</dt><dd>{result.records_analysed}</dd></div>
                  <div><dt>Predicted at</dt><dd>{formatDateTime(result.created_at)}</dd></div>
                </dl>
                {result.confidence_caveat ? (
                  <p className="inline-note">{result.confidence_caveat}</p>
                ) : null}
                {result.fallback_reason ? (
                  <p className="inline-note">Fallback reason: {result.fallback_reason}</p>
                ) : null}
                {result.matched_rules.length > 0 ? (
                  <ul className="plain-list">
                    {result.matched_rules.map((rule) => <li key={rule}>{rule}</li>)}
                  </ul>
                ) : null}
              </Panel>

              <Panel
                title="Class probabilities"
                subtitle="Mean per-class probability returned by the model path"
              >
                {probabilities.length > 0 ? (
                  <div className="bar-chart">
                    {probabilities.map(([name, probability]) => (
                      <div className="bar-row" key={name}>
                        <span className="bar-label">{name}</span>
                        <div className="bar-track">
                          <div
                            className="bar-fill"
                            style={{ width: `${Math.min(100, probability * 100)}%` }}
                          />
                        </div>
                        <span className="bar-value">{formatPercent(probability)}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="inline-note">
                    No class probabilities were returned because the rule-based path decided this
                    prediction. Provenance remains visible above.
                  </p>
                )}
              </Panel>
            </>
          ) : (
            <Panel title="Awaiting run" subtitle="No fabricated result is shown before a real API response">
              <p className="inline-note">
                Submit five numeric feature values to call the authenticated prediction workflow.
              </p>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
