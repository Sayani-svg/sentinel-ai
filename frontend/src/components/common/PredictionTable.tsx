import { EmptyState } from './EmptyState';
import { SourceTag } from './SourceTag';
import type { LocalPrediction } from '../../types';
import { formatDateTime, formatPercent } from '../../utils/format';

export function PredictionTable({
  records,
  emptyMessage = 'No real predictions have been recorded in this browser.',
}: {
  records: LocalPrediction[];
  emptyMessage?: string;
}) {
  if (records.length === 0) {
    return <EmptyState title="No predictions recorded" message={emptyMessage} />;
  }
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th>Time</th>
            <th>Prediction</th>
            <th>Class</th>
            <th>Severity</th>
            <th>Confidence</th>
            <th>Method</th>
          </tr>
        </thead>
        <tbody>
          {records.map((record) => (
            <tr key={`${record.id}-${record.recordedAt}`}>
              <td>{formatDateTime(record.created_at)}</td>
              <td><code>#{record.id}</code></td>
              <td><strong>{record.attack_type}</strong></td>
              <td>{record.severity}</td>
              <td>{formatPercent(record.confidence)}</td>
              <td>
                <SourceTag tone={record.prediction_source === 'model' ? 'actual' : 'neutral'}>
                  {record.prediction_source === 'model' ? 'ML model' : 'Rules fallback'}
                </SourceTag>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
