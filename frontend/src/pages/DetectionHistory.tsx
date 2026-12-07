import { useState } from 'react';
import { Link } from 'react-router-dom';
import { EmptyState } from '../components/common/EmptyState';
import { Panel } from '../components/common/Panel';
import { PredictionTable } from '../components/common/PredictionTable';
import { SourceTag } from '../components/common/SourceTag';
import { clearLocalPredictions, readLocalPredictions } from '../data/localHistory';

export function DetectionHistory() {
  const [records, setRecords] = useState(() => readLocalPredictions());

  return (
    <div className="page-stack">
      <section className="notice-panel">
        <div>
          <strong>No backend history endpoint</strong>
          <p>
            The FastAPI service currently has no prediction-list, upload-list or dashboard-summary
            route. This page therefore shows only real prediction responses stored by this browser;
            it does not create, estimate or replay historical records.
          </p>
        </div>
        <SourceTag tone="missing">GET /api/v1/predictions missing</SourceTag>
      </section>

      <Panel
        title="Locally recorded predictions"
        subtitle="Each row came from an actual POST /api/v1/predict response"
        action={
          records.length > 0 ? (
            <button
              type="button"
              className="button button--ghost"
              onClick={() => {
                clearLocalPredictions();
                setRecords([]);
              }}
            >
              Clear local records
            </button>
          ) : (
            <Link className="inline-link" to="/detection">Run detection</Link>
          )
        }
      >
        {records.length > 0 ? (
          <PredictionTable records={records} />
        ) : (
          <EmptyState
            title="No recorded predictions"
            message="Run a detection once to store a real response here. Nothing is prefilled or sampled."
          />
        )}
      </Panel>
    </div>
  );
}
