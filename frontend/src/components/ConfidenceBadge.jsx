const LABELS = { high: "High confidence", medium: "Moderate confidence", low: "Low confidence" };

export default function ConfidenceBadge({ level }) {
  if (!level) return null;
  return <span className={`badge badge-${level}`}>{LABELS[level] ?? level}</span>;
}
