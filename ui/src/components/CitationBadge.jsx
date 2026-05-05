export default function CitationBadge({ citation, index }) {
  const isDocument = citation.source_type === "uploaded_document";
  const isMockApi = citation.source_type === "mock_api";

  const backgroundColor = isDocument
    ? "#2563EB"
    : isMockApi
      ? "#16A34A"
      : "#7C3AED";

  const label = isDocument
    ? `Document ${citation.document_name || index + 1}`
    : isMockApi
      ? `API ${citation.api_name || index + 1}`
      : "AI Generated";

  const title = isDocument
    ? `Page ${citation.page_number || "?"} - ${citation.section || "Document section"}${citation.chunk_text ? ` | ${citation.chunk_text}` : ""}`
    : isMockApi
      ? `Endpoint: ${citation.api_endpoint || "unknown"}`
      : `Model: ${citation.model_name || "unknown"}`;

  return (
    <span
      title={title}
      className="inline-flex items-center rounded-full px-2.5 py-1 text-[11px] font-semibold text-white shadow-sm"
      style={{ backgroundColor }}
    >
      {label}
    </span>
  );
}
