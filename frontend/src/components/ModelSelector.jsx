import { useCallback, useEffect, useState } from "react";
import { api } from "../api.js";
import Notice from "./Notice.jsx";

/**
 * Lets the user/admin choose which trained model is used for predictions.
 * Models that are not trained yet are disabled and labelled accordingly.
 */
export default function ModelSelector({ onChange, compact = false }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    api.models().then(setData).catch((e) => setError(e.message));
  }, []);
  useEffect(load, [load]);

  const choose = async (key) => {
    setBusy(true);
    setError(null);
    try {
      const updated = await api.selectModel(key);
      setData(updated);
      onChange?.(updated);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  if (error && !data) return <Notice kind="warning">{error}</Notice>;
  if (!data) return <p className="muted">Loading models…</p>;

  return (
    <div className={compact ? "model-selector compact" : "model-selector"}>
      <label htmlFor="model-select" className="label">Model used for prediction</label>
      <select
        id="model-select"
        value={data.selected_model}
        disabled={busy || !data.any_model_available}
        onChange={(e) => choose(e.target.value)}
      >
        {data.models.map((m) => (
          <option key={m.key} value={m.key} disabled={!m.available}>
            {m.name}{m.available ? "" : " — not trained yet"}{m.is_best ? " ★ best" : ""}
          </option>
        ))}
      </select>
      {!data.any_model_available && <p className="muted small">Model not trained yet. Please train the model first.</p>}
      {error && <p className="error-text small">{error}</p>}
    </div>
  );
}
