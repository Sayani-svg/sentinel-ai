import { EmptyState } from '../common/EmptyState';
import { SourceTag } from '../common/SourceTag';
import type { LocalPrediction } from '../../types';
import { formatDateTime } from '../../utils/format';

export function RecentIncidents({ records }: { records: LocalPrediction[] }) {
  const alerts = records.filter((record) => record.attack_type !== 'Benign').slice(0, 6);
  if (alerts.length === 0) {
    return (
      <EmptyState
        title="No alerts recorded"
        message="Alerts appear only when a real prediction returns a non-benign class."
      />
    );
  }
  return (
    <div className="incident-list">
      {alerts.map((record) => (
        <div className="incident-row" key={`${record.id}-${record.recordedAt}`}>
          <div>
            <strong>{record.attack_type}</strong>
            <span>{formatDateTime(record.created_at)}</span>
          </div>
          <div className="incident-meta">
            <span className={`severity severity--${record.severity.toLowerCase()}`}>
              {record.severity}
            </span>
            <SourceTag tone={record.prediction_source === 'model' ? 'actual' : 'missing'}>
              {record.prediction_source === 'model' ? 'ML model' : 'Rules fallback'}
            </SourceTag>
          </div>
        </div>
      ))}
    </div>
  );
}
