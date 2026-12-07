import { EmptyState } from '../common/EmptyState';
import type { LocalPrediction } from '../../types';
import { formatDateTime } from '../../utils/format';

export function RecentUploads({ records }: { records: LocalPrediction[] }) {
  if (records.length === 0) {
    return (
      <EmptyState
        title="No upload ids recorded"
        message="The backend has no upload-list endpoint; only ids returned by real predictions are shown."
      />
    );
  }
  return (
    <div className="compact-table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Upload id</th>
            <th>Prediction id</th>
            <th>Recorded</th>
          </tr>
        </thead>
        <tbody>
          {records.slice(0, 6).map((record) => (
            <tr key={`${record.upload_id}-${record.id}`}>
              <td><code>#{record.upload_id}</code></td>
              <td><code>#{record.id}</code></td>
              <td>{formatDateTime(record.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
