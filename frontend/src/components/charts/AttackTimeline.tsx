import { EmptyState } from '../common/EmptyState';
import type { LocalPrediction } from '../../types';
import { formatNumber } from '../../utils/format';

function bucket(records: LocalPrediction[]) {
  const groups = new Map<string, { total: number; attacks: number }>();
  for (const record of records) {
    const key = record.created_at.slice(0, 10);
    const current = groups.get(key) ?? { total: 0, attacks: 0 };
    current.total += Math.max(1, record.records_analysed);
    if (record.attack_type !== 'Benign') {
      current.attacks += 1;
    }
    groups.set(key, current);
  }
  return [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));
}

export function AttackTimeline({ records }: { records: LocalPrediction[] }) {
  if (records.length === 0) {
    return (
      <EmptyState
        title="No recorded predictions"
        message="A timeline appears only after this browser records real responses from /api/v1/predict."
      />
    );
  }
  const data = bucket(records);
  const max = Math.max(...data.map(([, value]) => value.total), 1);
  return (
    <div className="bar-chart">
      {data.map(([date, value]) => (
        <div className="bar-row" key={date}>
          <span className="bar-label">{date}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(value.total / max) * 100}%` }} />
          </div>
          <span className="bar-value">
            {formatNumber(value.total)} · {formatNumber(value.attacks)} attacks
          </span>
        </div>
      ))}
    </div>
  );
}
