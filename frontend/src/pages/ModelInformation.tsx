import { Panel } from '../components/common/Panel';
import { SourceTag } from '../components/common/SourceTag';
import { researchReport, researchSources, validationReport } from '../data/research';
import { formatDateTime, formatNumber } from '../utils/format';

export function ModelInformation() {
  const artifact = validationReport.artifact_metadata;
  const training = validationReport.training_metadata;
  const split = validationReport.split_report;
  const config = Object.entries(researchReport.reproducibility.model_config);

  return (
    <div className="page-stack">
      <section className="notice-panel">
        <div>
          <strong>Verified artifact identity</strong>
          <p>
            Model details are read from the saved baseline validation report and the Day 4 research
            report. The prediction endpoint independently verifies the active artifact SHA-256 before
            using it.
          </p>
        </div>
        <SourceTag tone="research">Offline artifact metadata</SourceTag>
      </section>

      <Panel
        title="Model identity"
        subtitle="What the backend can serve and how it is identified"
        action={<SourceTag tone="research">{researchSources[1].file}</SourceTag>}
      >
        <div className="identity-grid">
          <div><span>Model type</span><strong>{String(artifact.model_config.estimator ?? 'unavailable')}</strong></div>
          <div><span>Reported model name</span><strong>{artifact.model_name}</strong></div>
          <div><span>Artifact identifier</span><strong><code>rf_baseline.pkl</code></strong></div>
          <div><span>Artifact version</span><strong>{artifact.version}</strong></div>
          <div><span>Verified SHA-256</span><strong><code className="hash-block">{researchReport.reproducibility.artifact_sha256}</code></strong></div>
          <div><span>Classes</span><strong>{artifact.classes.length}</strong></div>
        </div>
        <dl className="detail-list">
          {config.map(([key, value]) => (
            <div key={key}><dt>{key}</dt><dd><code>{String(value)}</code></dd></div>
          ))}
        </dl>
      </Panel>

      <div className="two-column">
        <Panel title="Training metadata" subtitle="Recorded by the baseline training run">
          <div className="fact-list">
            <div><span>Rows trained</span><strong>{formatNumber(training.rows_trained)}</strong></div>
            <div><span>Trained at</span><strong>{formatDateTime(training.trained_at)}</strong></div>
            <div><span>Dataset complete</span><strong><code>{String(training.dataset_complete)}</code></strong></div>
            <div><span>Incomplete reasons</span><strong>{training.incomplete_reasons.length}</strong></div>
            <div><span>Seed</span><strong>{validationReport.seed}</strong></div>
            <div><span>Validation rows</span><strong>{formatNumber(validationReport.validation_rows)}</strong></div>
          </div>
          <h3>Split proportions</h3>
          <div className="fact-list">
            {Object.entries(split.proportions).map(([name, value]) => (
              <div key={name}><span>{name}</span><strong>{value}</strong></div>
            ))}
          </div>
          <h3>Training class counts</h3>
          <div className="table-scroll">
            <table className="data-table numeric-table">
              <thead><tr><th>Class</th><th>Rows</th></tr></thead>
              <tbody>
                {artifact.classes.map((name) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td>{formatNumber(training.class_counts[name] ?? 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <div className="page-stack">
          <Panel title="Feature order" subtitle="Positional order required by the artifact">
            <ol className="ordered-list">
              {artifact.feature_order.map((name, index) => (
                <li key={name}><code>{name}</code><span>position {index + 1}</span></li>
              ))}
            </ol>
          </Panel>
          <Panel title="Class codes" subtitle="Probability columns returned by the model path">
            <div className="fact-list">
              {artifact.classes.map((name) => (
                <div key={name}><span>{name}</span><strong>{artifact.class_to_index[name]}</strong></div>
              ))}
            </div>
            <p className="inline-note">
              <code>Unknown</code> is a backend fallback label and is not part of the trained class set.
            </p>
          </Panel>
        </div>
      </div>

      <Panel title="Explicit limitations" subtitle="Stated in the saved research report">
        <ul className="plain-list">
          {researchReport.limitations.map((item) => <li key={item}>{item}</li>)}
        </ul>
        <p className="inline-note">
          Rule-based fallback retains its own provenance in every prediction response. A fallback
          result is not an ML model probability and is shown as such in Detection and History.
        </p>
      </Panel>
    </div>
  );
}
