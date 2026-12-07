import { AttackDistribution } from '../components/charts/AttackDistribution';
import { AttackTimeline } from '../components/charts/AttackTimeline';
import { Panel } from '../components/common/Panel';
import { PredictionTable } from '../components/common/PredictionTable';
import { SourceTag } from '../components/common/SourceTag';
import { readLocalPredictions } from '../data/localHistory';
import { researchReport } from '../data/research';

export function Analytics() {
  const records = readLocalPredictions();
  const observed = [...new Set(records.map((record) => record.attack_type))].map((label) => ({
    label,
    count: records.filter((record) => record.attack_type === label).length,
  }));
  const researchDistribution = researchReport.metrics.per_class.map((item) => ({
    label: item.class,
    count: item.support,
  }));

  return (
    <div className="page-stack">
      <section className="notice-panel">
        <div>
          <strong>History charts require real history</strong>
          <p>
            The backend has no prediction-list or dashboard-history endpoint. Charts below use only
            actual responses recorded by this browser plus the verified offline validation artifact.
            No sample or demo dataset is generated.
          </p>
        </div>
        <SourceTag tone="missing">No backend history endpoint</SourceTag>
      </section>

      <Panel
        title="Recorded attack category distribution"
        subtitle="Actual classes returned by /api/v1/predict in this browser"
        action={<SourceTag tone="actual">Actual API responses</SourceTag>}
      >
        <AttackDistribution
          data={observed}
          emptyMessage="No historical prediction chart is drawn until a real prediction is recorded."
        />
      </Panel>

      <div className="two-column">
        <Panel
          title="Recorded prediction timeline"
          subtitle="Daily counts derived from prediction.created_at"
        >
          <AttackTimeline records={records} />
        </Panel>
        <Panel
          title="Offline validation support"
          subtitle="Class support in the Day 4 validation partition — not live traffic"
          action={<SourceTag tone="research">Offline research</SourceTag>}
        >
          <AttackDistribution
            data={researchDistribution}
            emptyMessage="The research artifact did not contain per-class support."
          />
          <p className="inline-note">
            These counts are the <code>support</code> column of the saved validation dataset. They
            describe model evaluation, not detections observed in production.
          </p>
        </Panel>
      </div>

      <Panel title="Recorded runs" subtitle="The source rows behind the local charts">
        <PredictionTable records={records} />
      </Panel>
    </div>
  );
}
