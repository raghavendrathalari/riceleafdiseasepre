export default function ConfusionMatrix({ matrix, classNames }) {
  if (!matrix?.length) return null
  const pretty = (k) => k.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
  return (
    <div className="table-wrap">
      <table className="cm" aria-label="Confusion matrix (rows: true class, columns: predicted class)">
        <thead>
          <tr><th className="corner">True ↓ / Predicted →</th>{classNames.map((c) => <th key={c}>{pretty(c)}</th>)}</tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1
            return (
              <tr key={classNames[i]}>
                <th>{pretty(classNames[i])}</th>
                {row.map((v, j) => {
                  const share = v / total
                  return (
                    <td key={j} className={i === j ? 'diag' : ''} style={{ '--share': share }} title={`${(share * 100).toFixed(1)}% of true ${pretty(classNames[i])}`}>
                      {v}
                    </td>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
