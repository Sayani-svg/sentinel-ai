import { ConfusionMatrixChart } from '../components/charts/ConfusionMatrix';
import { ModelMetrics } from '../components/charts/ModelMetrics';
import { PermutationImportance } from '../components/charts/PermutationImportance';
import { Panel } from '../components/common/Panel';
import { SourceTag } from '../components/common/SourceTag';
import { researchArtifactSha256, researchReport, researchSources } from '../data/research';
import { formatDateTime, formatDecimal, formatNumber, formatPercent } from '../utils/format';

export function ResearchPerformance() {
  const { metrics, reproducibility, limitations, shap } = researchReport;
  const gap = metrics.macro_weighted_gap;

  return (
    <div className="page-stack">
      <section className="notice-panel">
        <div>
          <strong>Validation partition only</strong>
          <p>
            Every figure on this page is read from the saved Day 4 research artifacts. The test
            partition was not materialized, scored, or used for model selection, and none of these
            numbers describe live traffic.
          </p>
        </div>
        <SourceTag tone="research">Verified offline research</SourceTag>
      </section>

      <Panel
        title="Headline metrics"
        subtitle={`${formatNumber(metrics.rows)} rows · ${metrics.evaluation_split} split`}
        action={<SourceTag tone="research">{researchSources[0].file}</SourceTag>}
      >
        <ModelMetrics
          items={[
            { label: 'Accuracy', value: formatPercent(metrics.accuracy), hint: 'Validation rows' },
            { label: 'Macro-F1', value: formatDecimal(metrics.macro_f1), hint: 'Equal class weight' },
            {
              label: 'Weighted-F1',
              value: formatDecimal(metrics.weighted_f1),
              hint: 'Support-weighted',
            },
            {
              label: 'ROC-AUC (macro OvR)',
              value: formatDecimal(metrics.ranking.roc_auc_ovr_macro),
              hint: 'One-vs-rest',
            },
            {
              label: 'ROC-AUC (weighted)',
              value: formatDecimal(metrics.ranking.roc_auc_ovr_weighted),
              hint: 'One-vs-rest',
            },
            {
              label: 'PR-AUC (macro AP)',
              value: formatDecimal(metrics.ranking.pr_auc_macro),
              hint: 'Prevalence dependent',
              tone: 'warning',
            },
          ]}
        />
      </Panel>

      <Panel title="Per-class performance" subtitle="Precision, recall, F1 and support from the saved report">
        <div className="table-scroll">
          <table className="data-table numeric-table">
            <thead>
              <tr>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Support</th>
                <th>FNR</th>
                <th>ROC-AUC</th>
                <th>PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {metrics.per_class.map((item) => (
                <tr key={item.class}>
                  <td><strong>{item.class}</strong></td>
                  <td>{formatDecimal(item.precision)}</td>
                  <td>{formatDecimal(item.recall)}</td>
                  <td>{formatDecimal(item.f1)}</td>
                  <td>{formatNumber(item.support)}</td>
                  <td>{formatDecimal(item.false_negative_rate)}</td>
                  <td>{formatDecimal(item.roc_auc_ovr)}</td>
                  <td>{formatDecimal(item.pr_auc_average_precision)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel
        title="Confusion matrix"
        subtitle="Rows are true classes; columns are predicted classes"
        action={<SourceTag tone="research">Validation rows</SourceTag>}
      >
        <ConfusionMatrixChart matrix={metrics.confusion_matrix} />
      </Panel>

      <div className="two-column">
        <Panel
          title="Feature permutation importance"
          subtitle={`Mean macro-F1 drop · ${metrics.permutation_importance.n_repeats} repeats · scoring ${metrics.permutation_importance.scoring}`}
        >
          <PermutationImportance
            features={metrics.permutation_importance.features}
            ranking={metrics.permutation_importance.ranking}
          />
          <p className="inline-note">
            SHAP status: <code>{shap.status}</code>. {shap.reason}
          </p>
        </Panel>

        <Panel title="Class imbalance and rare-class limits" subtitle="Why macro-F1 and weighted-F1 diverge">
          <div className="fact-list">
            <div><span>Weighted minus macro-F1</span><strong>{formatDecimal(gap.weighted_minus_macro)}</strong></div>
            <div><span>Dominant class</span><strong>{gap.dominant_class} ({formatNumber(gap.dominant_class_support)})</strong></div>
            <div><span>Rarest class</span><strong>{gap.rarest_class} ({formatNumber(gap.rarest_class_support)})</strong></div>
            <div><span>Max/min support ratio</span><strong>{formatDecimal(gap.support_ratio_max_over_min, 0)}</strong></div>
          </div>
          <p>{gap.analysis}</p>
          <ul className="plain-list">
            {limitations.map((item) => <li key={item}>{item}</li>)}
          </ul>
        </Panel>
      </div>

      <Panel title="Reproducibility" subtitle="Provenance recorded alongside the evaluation">
        <dl className="detail-list">
          <div><dt>Experiment</dt><dd>{researchReport.experiment}</dd></div>
          <div><dt>Evaluation data</dt><dd>{researchReport.evaluation_data}</dd></div>
          <div><dt>Test partition used</dt><dd><code>{String(researchReport.test_partition_used)}</code></dd></div>
          <div><dt>Report created</dt><dd>{formatDateTime(reproducibility.created_at)}</dd></div>
          <div><dt>Model</dt><dd>{reproducibility.model_name}</dd></div>
          <div>
            <dt>Artifact SHA-256</dt>
            <dd><code>{researchArtifactSha256}</code></dd>
          </div>
          <div><dt>Feature order</dt><dd><code>{reproducibility.feature_order.join(', ')}</code></dd></div>
          <div>
            <dt>Runtime</dt>
            <dd>
              {Object.entries(reproducibility.runtime_versions)
                .map(([name, version]) => `${name} ${version}`)
                .join(' · ')}
            </dd>
          </div>
          <div>
            <dt>Saved sources</dt>
            <dd>{researchSources.map((source) => source.file).join(', ')}</dd>
          </div>
        </dl>
      </Panel>
    </div>
  );
}
