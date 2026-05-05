import { useState } from "react";
import CitationBadge from "./CitationBadge";

// ── Icon helper — maps content patterns to relevant emojis ────────────────────
function getLineIcon(text) {
  const t = text.toLowerCase();
  if (/\b(warning|caution|careful|danger|alert)\b/.test(t)) return "⚠️ ";
  if (/\b(note|notice|important|remember|keep in mind)\b/.test(t)) return "📌 ";
  if (/\b(tip|hint|pro tip|trick|suggestion)\b/.test(t)) return "💡 ";
  if (/\b(error|issue|problem|failed|failure|bug)\b/.test(t)) return "❌ ";
  if (/\b(success|done|completed|approved|confirmed)\b/.test(t)) return "✅ ";
  if (/\b(info|information|details|overview)\b/.test(t)) return "ℹ️ ";
  if (/\b(step \d|step-\d)\b/.test(t)) return "🔹 ";
  if (/\b(deadline|due date|schedule|date|time)\b/.test(t)) return "📅 ";
  if (/\b(contact|email|phone|reach out)\b/.test(t)) return "📧 ";
  if (/\b(link|url|website|portal|login|access)\b/.test(t)) return "🔗 ";
  if (/\b(document|file|attachment|form|pdf)\b/.test(t)) return "📄 ";
  if (/\b(policy|rule|regulation|compliance|guideline)\b/.test(t)) return "📋 ";
  if (/\b(tool|workflow|project|team|people|profile)\b/.test(t)) return "👥 ";
  if (/\b(api|service|integration|request|support|system)\b/.test(t)) return "🖥️ ";
  return "";
}

// ── Heading icon — based on heading text ─────────────────────────────────────
function getHeadingIcon(text) {
  const t = text.toLowerCase();
  if (/\b(summary|overview|introduction)\b/.test(t)) return "📊 ";
  if (/\b(step|process|procedure|how to)\b/.test(t)) return "🔄 ";
  if (/\b(requirement|eligibility|criteria)\b/.test(t)) return "✅ ";
  if (/\b(contact|support|help)\b/.test(t)) return "📞 ";
  if (/\b(policy|rule|regulation)\b/.test(t)) return "📋 ";
  if (/\b(benefit|advantage|feature)\b/.test(t)) return "⭐ ";
  if (/\b(document|file|form)\b/.test(t)) return "📄 ";
  if (/\b(note|important|warning)\b/.test(t)) return "📌 ";
  if (/\b(result|output|answer)\b/.test(t)) return "💬 ";
  return "▸ ";
}

// ── Inline markdown renderer ──────────────────────────────────────────────────
function renderInline(text, searchTerm) {
  const parts = [];
  const re = /(`[^`]+`)|(\*\*(.+?)\*\*)|(\*(.+?)\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parts.push(highlightSegment(text.slice(last, m.index), searchTerm));
    if (m[1]) parts.push(<code key={m.index} className="bg-gray-200 text-purple-800 rounded px-1 py-0.5 text-xs font-mono">{m[1].slice(1,-1)}</code>);
    else if (m[2]) parts.push(<strong key={m.index} className="font-bold text-gray-900">{m[3]}</strong>);
    else if (m[4]) parts.push(<em key={m.index}>{m[5]}</em>);
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push(highlightSegment(text.slice(last), searchTerm));
  return parts.length ? parts : text;
}

// ── Highlight a plain text segment by searchTerm ──────────────────────────────
function highlightSegment(text, searchTerm) {
  if (!searchTerm || !text) return text;
  const escaped = searchTerm.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const parts = text.split(new RegExp(`(${escaped})`, "gi"));
  return parts.map((p, i) =>
    p.toLowerCase() === searchTerm.toLowerCase()
      ? <mark key={i} className="bg-yellow-200 text-gray-900 rounded px-0.5">{p}</mark>
      : p
  );
}

// ── Markdown table detector ───────────────────────────────────────────────────
function isTableRow(line) {
  return line.trim().startsWith("|") && line.trim().endsWith("|");
}

function isSeparatorRow(line) {
  return isTableRow(line) && /^\|[\s|:-]+\|$/.test(line.trim());
}

function parseTableRow(line) {
  return line.trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

// ── Markdown table renderer ───────────────────────────────────────────────────
function MarkdownTable({ headers, rows, searchTerm }) {
  return (
    <div className="my-2 overflow-x-auto rounded-lg border border-purple-100 shadow-sm">
      <table className="min-w-full text-xs">
        <thead>
          <tr className="bg-purple-50">
            {headers.map((h, i) => (
              <th
                key={i}
                className="px-3 py-2 text-left font-semibold text-purple-800 border-b border-purple-200 whitespace-nowrap"
              >
                {renderInline(h, searchTerm)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, ri) => (
            <tr
              key={ri}
              className={ri % 2 === 0 ? "bg-white" : "bg-purple-50/40"}
            >
              {row.map((cell, ci) => (
                <td
                  key={ci}
                  className="px-3 py-2 text-gray-700 border-b border-purple-50 align-top"
                >
                  {renderInline(cell, searchTerm)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function MarkdownBot({ text, searchTerm }) {
  const lines = text.split("\n");
  const elements = [];
  let i = 0;
  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    // ── Code block ──────────────────────────────────────────────────────────
    if (trimmed.startsWith("```")) {
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      elements.push(
        <pre key={i} className="bg-gray-800 text-green-300 rounded-lg p-3 my-2 text-xs overflow-x-auto font-mono whitespace-pre-wrap">
          {codeLines.join("\n")}
        </pre>
      );
      i++; continue;
    }

    // ── Markdown table ───────────────────────────────────────────────────────
    if (isTableRow(trimmed) && i + 1 < lines.length && isSeparatorRow(lines[i + 1])) {
      const headers = parseTableRow(trimmed);
      const rows = [];
      i += 2; // skip header + separator
      while (i < lines.length && isTableRow(lines[i].trim())) {
        rows.push(parseTableRow(lines[i]));
        i++;
      }
      elements.push(
        <MarkdownTable key={`table-${i}`} headers={headers} rows={rows} searchTerm={searchTerm} />
      );
      continue;
    }

    // ── Headings — bold with icon ────────────────────────────────────────────
    const hm = trimmed.match(/^(#{1,3})\s+(.+)/);
    if (hm) {
      const level = hm[1].length;
      const headingText = hm[2];
      const icon = getHeadingIcon(headingText);

      let cls, iconCls;
      if (level === 1) {
        cls = "text-base font-bold text-purple-900 mt-3 mb-1.5 pb-1 border-b border-purple-100";
        iconCls = "text-purple-600";
      } else if (level === 2) {
        cls = "text-sm font-bold text-purple-800 mt-2.5 mb-1";
        iconCls = "text-purple-500";
      } else {
        cls = "text-sm font-bold text-purple-700 mt-2 mb-0.5";
        iconCls = "text-purple-400";
      }

      elements.push(
        <p key={i} className={cls}>
          <span className={iconCls}>{icon}</span>
          {renderInline(headingText, searchTerm)}
        </p>
      );
      i++; continue;
    }

    // ── Blockquote ───────────────────────────────────────────────────────────
    if (trimmed.startsWith("> ")) {
      elements.push(
        <blockquote key={i} className="border-l-4 border-purple-400 pl-3 my-1 text-gray-600 italic text-sm bg-purple-50 rounded-r py-1">
          {renderInline(trimmed.slice(2), searchTerm)}
        </blockquote>
      );
      i++; continue;
    }

    // ── Unordered list ───────────────────────────────────────────────────────
    if (/^[-*]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ""));
        i++;
      }
      elements.push(
        <ul key={i} className="my-1.5 space-y-1 pl-1">
          {items.map((it, idx) => {
            const icon = getLineIcon(it);
            return (
              <li key={idx} className="text-sm flex items-start gap-1.5">
                <span className="mt-0.5 text-purple-500 flex-shrink-0">
                  {icon || "•"}
                </span>
                <span>{renderInline(it, searchTerm)}</span>
              </li>
            );
          })}
        </ul>
      );
      continue;
    }

    // ── Ordered list ─────────────────────────────────────────────────────────
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i++;
      }
      elements.push(
        <ol key={i} className="my-1.5 space-y-1 pl-1">
          {items.map((it, idx) => (
            <li key={idx} className="text-sm flex items-start gap-1.5">
              <span className="mt-0.5 text-purple-600 font-bold flex-shrink-0 min-w-[1.2rem]">
                {idx + 1}.
              </span>
              <span>{renderInline(it, searchTerm)}</span>
            </li>
          ))}
        </ol>
      );
      continue;
    }

    // ── Horizontal rule ──────────────────────────────────────────────────────
    if (/^[-*_]{3,}$/.test(trimmed)) {
      elements.push(<hr key={i} className="border-purple-200 my-2"/>);
      i++; continue;
    }

    // ── Empty line ───────────────────────────────────────────────────────────
    if (trimmed === "") {
      elements.push(<div key={i} className="h-1"/>);
      i++; continue;
    }

    // ── Regular paragraph — with icon if content matches ─────────────────────
    const paraIcon = getLineIcon(trimmed);
    elements.push(
      <p key={i} className="text-sm leading-relaxed">
        {paraIcon && <span>{paraIcon}</span>}
        {renderInline(trimmed, searchTerm)}
      </p>
    );
    i++;
  }
  return <div className="space-y-0.5">{elements}</div>;
}

// ── Citation / document links ─────────────────────────────────────────────────
function CitationLinks({ citations }) {
  if (!citations || citations.length === 0) return null;

  const seen = new Set();
  const unique = citations.filter((c) => {
    const key = c.document_name || c.source_id;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });

  return (
    <div className="mt-2 pt-2 border-t border-purple-100">
      <p className="text-[10px] font-semibold text-gray-400 uppercase tracking-wide mb-1">
        📎 Source Documents
      </p>
      <div className="flex flex-col gap-1">
        {unique.map((c, idx) => {
          const label = c.document_name || `Document ${idx + 1}`;
          const href  = c.url || null;
          return href ? (
            <a
              key={idx}
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-xs text-purple-700 hover:text-purple-900 hover:underline font-medium"
            >
              <span>📄</span>
              <span className="truncate">{label}</span>
              <span className="text-gray-400 text-[10px]">↗</span>
            </a>
          ) : (
            <span
              key={idx}
              className="inline-flex items-center gap-1 text-xs text-gray-500 font-medium"
              title={c.snippet || ""}
            >
              <span>📄</span>
              <span className="truncate">{label}</span>
            </span>
          );
        })}
      </div>
    </div>
  );
}

// ── Tick icons ────────────────────────────────────────────────────────────────
function SingleTick() {
  return (
    <svg className="inline w-3.5 h-3.5 text-gray-400 ml-1" viewBox="0 0 16 16" fill="none">
      <path d="M3 8l4 4 6-7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
    </svg>
  );
}
function DoubleTick() {
  return (
    <svg className="inline w-4 h-3.5 text-purple-400 ml-1" viewBox="0 0 20 16" fill="none">
      <path d="M1 8l4 4 6-7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
      <path d="M7 8l4 4 6-7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
    </svg>
  );
}

// ── Copy button (shared) ──────────────────────────────────────────────────────
function CopyButton({ text, className = "" }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = () => {
    navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };
  return (
    <button
      onClick={handleCopy}
      title="Copy message"
      className={`absolute -top-2 -right-2 opacity-0 group-hover:opacity-100 transition-opacity
                  bg-white border border-gray-200 rounded-full w-6 h-6 flex items-center justify-center
                  shadow text-gray-500 hover:text-purple-700 hover:border-purple-300 text-xs ${className}`}
    >
      {copied ? "✓" : "⧉"}
    </button>
  );
}

// ── Message component ─────────────────────────────────────────────────────────
export default function Message({ message, onReact, searchTerm }) {
  const isUser = message.sender === "user";
  const [reaction, setReaction] = useState(message.reaction || null);

  const handleReact = (emoji) => {
    const next = reaction === emoji ? null : emoji;
    setReaction(next);
    onReact?.(message.id, next);
  };

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} group`}>
      <div className="flex flex-col max-w-[85%]">

        {/* Bubble */}
        <div className="relative">
          <div
            className={`px-4 py-2.5 rounded-2xl text-sm shadow
              ${isUser
                ? "bg-purple-700 text-white rounded-br-none"
                : "bg-white text-gray-800 rounded-bl-none border border-purple-100"
              }
            `}
          >
            {isUser ? (
              <p className="text-sm leading-relaxed">
                {highlightSegment(message.text, searchTerm)}
              </p>
            ) : (
              <>
                <MarkdownBot text={message.text} searchTerm={searchTerm} />
                <CitationBadges citations={message.citations} />
              </>
            )}
          </div>

          {/* Copy button — both user and bot messages, appears on hover */}
          <CopyButton text={message.text} />
        </div>

        {/* Time + delivery status */}
        <div className={`flex items-center gap-1 mt-1 ${isUser ? "justify-end" : "justify-start"}`}>
          <span className="text-xs text-gray-400">{message.time}</span>
          {isUser && (
            message.status === "sent"
              ? <SingleTick />
              : <DoubleTick />
          )}
        </div>

        {/* Reactions — bot messages only */}
        {!isUser && (
          <div className="flex items-center gap-1 mt-1">
            {["👍", "👎"].map((emoji) => (
              <button
                key={emoji}
                onClick={() => handleReact(emoji)}
                className={`text-sm px-1.5 py-0.5 rounded-full border transition
                  ${reaction === emoji
                    ? "bg-purple-100 border-purple-300 scale-110"
                    : "bg-white border-gray-200 opacity-0 group-hover:opacity-100 hover:border-purple-200"
                  }`}
                title={emoji === "👍" ? "Helpful" : "Not helpful"}
              >
                {emoji}
              </button>
            ))}
            {reaction && (
              <span className="text-xs text-gray-400 ml-1">
                {reaction === "👍" ? "Marked helpful" : "Feedback noted"}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function CitationBadges({ citations }) {
  if (!citations || citations.length === 0) return null;

  return (
    <div className="mt-2 flex flex-wrap gap-2 border-t border-purple-100 pt-2">
      {citations.map((citation, idx) => (
        <CitationBadge
          key={`${citation.source_id || citation.document_name || citation.api_name || "citation"}-${idx}`}
          citation={citation}
          index={idx}
        />
      ))}
    </div>
  );
}
