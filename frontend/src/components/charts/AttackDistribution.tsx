import { EmptyState } from '../common/EmptyState';
import { formatNumber } from '../../utils/format';

interface DistributionItem {
  label: string;
  count: number;
}

export function AttackDistribution({
  data,
  emptyMessage,
}: {
  data: DistributionItem[];
  emptyMessage: string;
}) {
  const max = Math.max(0, ...data.map((item) => item.count));
  if (max === 0) {
    return <EmptyState title="No data to chart" message={emptyMessage} />;
  }
  return (
    <div className="bar-chart">
      {data.map((item) => (
        <div className="bar-row" key={item.label}>
          <span className="bar-label">{item.label}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(item.count / max) * 100}%` }} />
          </div>
          <span className="bar-value">{formatNumber(item.count)}</span>
        </div>
      ))}
    </div>
  );
}
