import { Link } from 'react-router-dom';
import { AttackDistribution } from '../components/charts/AttackDistribution';
import { ModelMetrics } from '../components/charts/ModelMetrics';
import { PredictionTable } from '../components/common/PredictionTable';
import { Panel } from '../components/common/Panel';
import { SourceTag } from '../components/common/SourceTag';
import { RecentIncidents } from '../components/dashboard/RecentIncidents';
import { RecentUploads } from '../components/dashboard/RecentUploads';
import { ThreatCards } from '../components/dashboard/ThreatCards';
import { readLocalPredictions } from '../data/localHistory';
import { researchReport } from '../data/research';
import { formatDecimal, formatNumber, formatPercent } from '../utils/format';

export function Overview() {
  const records = readLocalPredictions();
  const flows = records.reduce((sum, record) => sum + record.records_analysed, 0);
  const benign = records.filter((record) => record.attack_type === 'Benign').length;
  const attacks = records.filter((record) => record.attack_type !== 'Benign').length;
  const distribution = [...new Set(records.map((record) => record.attack_type))].map((label) => ({
    label,
    count: records.filter((record) => record.attack_type === label).length,
  }));

  return (
    <div className="page-stack">
      <section className="notice-panel">
        <div>
          <strong>Provenance first</strong>
          <p>
            No demo traffic, sample alerts or invented detection counts are included. The backend
            currently exposes no history or dashboard summary endpoint, so live figures are limited
            to real prediction responses recorded by this browser.
          </p>
        </div>
        <SourceTag tone="missing">History API unavailable</SourceTag>
      </section>

      <Panel title="Status" subtitle="Actual recorded predictions, not global traffic">
        <ThreatCards flows={flows} benign={benign} attacks={attacks} hasRecords={records.length > 0} />
      </Panel>

      <div className="two-column">
        <Panel
          title="Recent predictions"
          subtitle="Real responses from POST /api/v1/predict"
          action={<Link className="inline-link" to="/history">Open history</Link>}
        >
          <PredictionTable records={records} />
        </Panel>
        <Panel title="Recent alerts" subtitle="Non-benign classes from the same recorded runs">
          <RecentIncidents records={records} />
        </Panel>
      </div>

      <div className="two-column">
        <Panel
          title="Recorded class distribution"
          subtitle="Only classes observed in this browser's real predictions"
        >
          <AttackDistribution
            data={distribution}
            emptyMessage="Run a detection to create a real class distribution."
          />
        </Panel>
        <Panel title="Recent upload ids" subtitle="No backend upload-list endpoint exists">
          <RecentUploads records={records} />
        </Panel>
      </div>

      <Panel
        title="Offline research reference"
        subtitle="Verified Day 4 validation evidence — not live traffic or a production detection count"
        action={<SourceTag tone="research">Offline research</SourceTag>}
      >
        <ModelMetrics
          items={[
            {
              label: 'Validation rows',
              value: formatNumber(researchReport.metrics.rows),
              hint: researchReport.metrics.evaluation_split,
            },
            {
              label: 'Classes evaluated',
              value: formatNumber(researchReport.metrics.per_class.length),
              hint: 'CICIDS2017 label vocabulary',
            },
            {
              label: 'Accuracy',
              value: formatPercent(researchReport.metrics.accuracy),
              hint: 'Validation partition only',
            },
            {
              label: 'Macro-F1',
              value: formatDecimal(researchReport.metrics.macro_f1),
              hint: 'Equal weight per class',
            },
          ]}
        />
        <p className="inline-note">
          The research report explicitly records <code>test_partition_used: false</code>. These
          figures are a reproducible offline reference, not live network observations.
        </p>
      </Panel>
    </div>
  );
}
