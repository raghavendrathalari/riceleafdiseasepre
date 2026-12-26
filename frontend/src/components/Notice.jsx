/** Small inline message box. kind: "error" | "warning" | "info" */
export default function Notice({ kind = "info", title, children }) {
  return (
    <div className={`notice notice-${kind}`} role={kind === "error" ? "alert" : "status"}>
      {title && <strong>{title}</strong>}
      <div>{children}</div>
    </div>
  );
}
