import { useState, useRef, useEffect } from "react";

const SpeechRecognition =
  window.SpeechRecognition || window.webkitSpeechRecognition || null;

const MIN_ROWS = 1;
const MAX_ROWS = 6; // textarea grows up to 6 lines then scrolls

// `disabled` prop now means "sending is disabled" — typing is always allowed.
export default function ChatInput({ onSend, disabled }) {
  const [input, setInput]             = useState("");
  const [isListening, setIsListening] = useState(false);
  const [voiceError,  setVoiceError]  = useState("");
  const recognitionRef = useRef(null);
  const errorTimerRef  = useRef(null);
  const textareaRef    = useRef(null);

  // ── Auto-grow textarea ────────────────────────────────────────────────────
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    const lineH    = parseInt(getComputedStyle(el).lineHeight) || 20;
    const maxH     = lineH * MAX_ROWS + 16;
    el.style.height = Math.min(el.scrollHeight, maxH) + "px";
    el.style.overflowY = el.scrollHeight > maxH ? "auto" : "hidden";
  }, [input]);

  // ── Speech Recognition init ───────────────────────────────────────────────
  useEffect(() => {
    if (!SpeechRecognition) return;
    const rec = new SpeechRecognition();
    rec.lang           = "en-US";
    rec.interimResults = true;
    rec.continuous     = false;

    rec.onresult = (e) => {
      let finalTranscript = "";

      for (let i = 0; i < e.results.length; i++) {
        if (e.results[i].isFinal) {
          finalTranscript += e.results[i][0].transcript;
        }
      }

      if (finalTranscript) {
        setInput((prev) =>
          prev ? prev + " " + finalTranscript : finalTranscript
        );
      }
    };

    rec.onerror = (e) => {
      if (e.error !== "no-speech") {
        showError(
          e.error === "not-allowed"
            ? "Microphone access denied. Check browser permissions."
            : `Voice error: ${e.error}`
        );
      }
      setIsListening(false);
    };

    rec.onend = () => setIsListening(false);

    recognitionRef.current = rec;
    return () => rec.abort();
  }, []);

  const showError = (msg) => {
    setVoiceError(msg);
    clearTimeout(errorTimerRef.current);
    errorTimerRef.current = setTimeout(() => setVoiceError(""), 3500);
  };

  const toggleListening = () => {
    if (!SpeechRecognition) {
      showError("Your browser doesn't support voice input. Try Chrome or Edge.");
      return;
    }
    if (isListening) {
      recognitionRef.current.stop();
      setIsListening(false);
    } else {
      setVoiceError("");
      setIsListening(true);
      recognitionRef.current.start();
    }
  };

  // ── Send ──────────────────────────────────────────────────────────────────
  // Sending is blocked while `disabled` (bot is responding), but the user
  // can still type and queue up their next message.
  const sendMessage = () => {
    if (!input.trim() || disabled) return;
    if (isListening) {
      recognitionRef.current.stop();
      setIsListening(false);
    }
    onSend(input.trim());
    setInput("");
  };

  const handleKeyDown = (e) => {
    // Enter sends (if not disabled); Shift+Enter adds a newline
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="bg-white border-t" style={{ cursor: "default" }}>

      {/* Voice error banner */}
      {voiceError && (
        <div className="px-4 py-1 text-xs text-red-600 bg-red-50 border-b border-red-100">
          {voiceError}
        </div>
      )}

      {/* "Bot is thinking" hint while disabled */}
      {disabled && (
        <div className="px-4 py-1 flex items-center gap-2 text-xs text-purple-600 bg-purple-50 border-b border-purple-100">
          <span className="animate-pulse">⏳</span>
          Generating response… you can type your next message
        </div>
      )}

      {/* Listening indicator */}
      {isListening && (
        <div className="px-4 py-1 flex items-center gap-2 text-xs text-purple-700 bg-purple-50 border-b border-purple-100">
          <span className="relative flex h-2 w-2">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-purple-400 opacity-75" />
            <span className="relative inline-flex rounded-full h-2 w-2 bg-purple-600" />
          </span>
          Listening… speak now
        </div>
      )}

      {/* Input row */}
      <div className="p-3 flex items-end gap-2">

        {/* ── Auto-growing textarea — always enabled for typing ── */}
        <textarea
          ref={textareaRef}
          rows={MIN_ROWS}
          placeholder={isListening ? "Listening…" : disabled ? "Type your next message…" : "Type your message here..."}
          className={`flex-1 border rounded-xl px-4 py-2 focus:outline-none focus:ring-2 resize-none transition leading-5
            ${isListening
              ? "border-purple-400 ring-2 ring-purple-300 bg-purple-50 focus:ring-purple-400"
              : "focus:ring-purple-400"
            }
          `}
          style={{ minHeight: "38px", maxHeight: `${20 * MAX_ROWS + 16}px`, overflowY: "hidden" }}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          // textarea is NEVER disabled — user can always type
        />

        {/* Mic button — disabled while bot is responding */}
        {SpeechRecognition && (
          <button
            type="button"
            onClick={toggleListening}
            disabled={disabled}
            title={isListening ? "Stop recording" : "Speak your message"}
            className={`w-9 h-9 flex-shrink-0 flex items-center justify-center rounded-xl transition-all
              ${isListening
                ? "bg-red-500 hover:bg-red-600 text-white animate-pulse"
                : "bg-gray-100 hover:bg-purple-100 text-gray-500 hover:text-purple-700"
              }
              ${disabled ? "opacity-50 cursor-not-allowed" : ""}
            `}
          >
            {isListening ? (
              <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" viewBox="0 0 24 24" fill="currentColor">
                <rect x="6" y="6" width="12" height="12" rx="2" />
              </svg>
            ) : (
              <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 1a4 4 0 0 1 4 4v6a4 4 0 0 1-8 0V5a4 4 0 0 1 4-4z"/>
                <path d="M19 10a1 1 0 0 0-2 0 5 5 0 0 1-10 0 1 1 0 0 0-2 0 7 7 0 0 0 6 6.93V19H9a1 1 0 0 0 0 2h6a1 1 0 0 0 0-2h-2v-2.07A7 7 0 0 0 19 10z"/>
              </svg>
            )}
          </button>
        )}

        {/* Send button — disabled while bot is responding OR input is empty */}
        <button
          type="button"
          onClick={sendMessage}
          disabled={disabled || !input.trim()}
          title={disabled ? "Wait for the response to finish" : "Send message"}
          className={`w-9 h-9 flex-shrink-0 flex items-center justify-center bg-purple-700 text-white rounded-xl transition
            hover:bg-purple-800
            ${(disabled || !input.trim()) ? "opacity-50 cursor-not-allowed" : ""}
          `}
        >
          ➤
        </button>
      </div>
    </div>
  );
}