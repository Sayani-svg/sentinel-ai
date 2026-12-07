import type { ConfusionMatrix } from '../../types';
import { formatNumber } from '../../utils/format';

export function ConfusionMatrixChart({ matrix }: { matrix: ConfusionMatrix }) {
  const max = Math.max(1, ...matrix.matrix.flat());
  const shade = (value: number) => {
    if (value === 0) {
      return 'rgba(17, 26, 43, 0)';
    }
    const intensity = Math.log10(value + 1) / Math.log10(max + 1);
    return `rgba(77, 163, 255, ${(0.08 + intensity * 0.42).toFixed(3)})`;
  };

  return (
    <div className="matrix-scroll">
      <table className="matrix-table">
        <thead>
          <tr>
            <th className="matrix-corner">
              {matrix.row_label} / {matrix.column_label}
            </th>
            {matrix.class_order.map((name) => (
              <th key={name}>{name}</th>
            ))}
            <th>Total</th>
          </tr>
        </thead>
        <tbody>
          {matrix.class_order.map((rowName, rowIndex) => (
            <tr key={rowName}>
              <th scope="row">{rowName}</th>
              {matrix.class_order.map((columnName, columnIndex) => {
                const value = matrix.matrix[rowIndex][columnIndex];
                return (
                  <td
                    key={columnName}
                    className={rowIndex === columnIndex ? 'diagonal' : ''}
                    style={{ backgroundColor: shade(value) }}
                    title={`${rowName} → ${columnName}: ${formatNumber(value)}`}
                  >
                    {formatNumber(value)}
                  </td>
                );
              })}
              <td className="matrix-total">{formatNumber(matrix.row_totals[rowIndex])}</td>
            </tr>
          ))}
          <tr className="matrix-footer">
            <th scope="row">Predicted total</th>
            {matrix.column_totals.map((value, index) => (
              <td key={matrix.class_order[index]}>{formatNumber(value)}</td>
            ))}
            <td className="matrix-total">{formatNumber(matrix.total)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
