import { useEffect, useRef, useState, useCallback } from "react";
import { FiSearch, FiX, FiChevronDown } from "react-icons/fi";
import Message from "./Message";
import ChatInput from "./ChatInput";
import { sendChatMessage } from "../config/authService";
import { useAuth } from "../context/AuthContext";

const MIN_W = 300;
const MIN_H = 360;
const MAX_W = 850;
const MAX_H = 920;
const DEFAULT_W = 360;
const DEFAULT_H = 540;
const EDGE = 8;

function WelcomeCard({ userName, onQuickAction }) {
  const firstName = userName?.split(" ")[0] || "there";
  const actions = [
    { label: "Example doc lookup", msg: "Show me the travel document example" },
    { label: "Summarize a source", msg: "Summarize the employee handbook example" },
    { label: "Explain the flow", msg: "How does this framework route a request?" },
    { label: "Integration idea", msg: "What kind of client can I plug into this project?" },
  ];

  return (
    <div className="flex flex-col items-center text-center px-4 py-6 space-y-4">
      <div className="w-16 h-16 bg-purple-100 rounded-full flex items-center justify-center text-3xl shadow">
        🤖
      </div>
      <div>
        <h2 className="text-base font-bold text-gray-800">Hi, {firstName}!</h2>
        <p className="text-xs text-gray-500 mt-1">
          This is the example chatbot UI for the framework. Replace the prompts,
          branding, and behavior with your project-specific experience.
        </p>
      </div>
      <div className="grid grid-cols-2 gap-2 w-full">
        {actions.map((a) => (
          <button
            key={a.label}
            onClick={() => onQuickAction(a.msg)}
            className="bg-white border border-purple-200 hover:bg-purple-50 hover:border-purple-400 text-xs font-medium text-gray-700 rounded-xl px-3 py-2.5 transition text-left shadow-sm"
          >
            {a.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export default function Chatbot({ isOpen, onClose, onUnreadChange }) {
  const { user } = useAuth();
  const [messages, setMessages] = useState([]);
  const [isTyping, setIsTyping] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const [searchIdx, setSearchIdx] = useState(0);
  const [isMinimized, setIsMinimized] = useState(false);
  const [size, setSize] = useState({ width: DEFAULT_W, height: DEFAULT_H });
  const [position, setPosition] = useState({ x: window.innerWidth - DEFAULT_W - 24, y: window.innerHeight - DEFAULT_H - 24 });

  const searchInputRef = useRef(null);
  const boxRef = useRef(null);
  const bodyRef = useRef(null);
  const dragDataRef = useRef(null);
  const resizeDataRef = useRef(null);

  const matchIds = messages
    .filter((m) => searchTerm && m.text.toLowerCase().includes(searchTerm.toLowerCase()))
    .map((m) => m.id);

  useEffect(() => {
    setSearchIdx(0);
  }, [searchTerm]);

  useEffect(() => {
    if (searchOpen) {
      setTimeout(() => searchInputRef.current?.focus(), 50);
    } else {
      setSearchTerm("");
    }
  }, [searchOpen]);

  useEffect(() => {
    if (!isOpen) return;
    const unreadCount = messages.filter((m) => m.sender === "bot" && !m.read).length;
    onUnreadChange?.(unreadCount);
  }, [isOpen, messages, onUnreadChange]);

  useEffect(() => {
    if (!isOpen) return;
    setMessages((prev) =>
      prev.map((m) => (m.sender === "bot" ? { ...m, read: true } : m))
    );
    onUnreadChange?.(0);
  }, [isOpen, onUnreadChange]);

  useEffect(() => {
    function handleWindowResize() {
      setPosition((prev) => ({
        x: Math.min(prev.x, window.innerWidth - size.width - EDGE),
        y: Math.min(prev.y, window.innerHeight - size.height - EDGE),
      }));
    }

    window.addEventListener("resize", handleWindowResize);
    return () => window.removeEventListener("resize", handleWindowResize);
  }, [size.height, size.width]);

  const scrollToMatch = useCallback((ids, idx) => {
    const el = document.getElementById(`msg-${ids[idx]}`);
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, []);

  const handleSearchNext = () => {
    if (!matchIds.length) return;
    const next = (searchIdx + 1) % matchIds.length;
    setSearchIdx(next);
    scrollToMatch(matchIds, next);
  };

  const handleSend = async (text) => {
    const userMessage = {
      id: crypto.randomUUID(),
      sender: "user",
      text,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      status: "sent",
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsTyping(true);

    try {
      const result = await sendChatMessage(text);
      const citations = result.citations || [];

      const botMessage = {
        id: crypto.randomUUID(),
        sender: "bot",
        text: result.response || "No response received.",
        time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        citations: result.success ? citations : [],
        read: isOpen,
      };

      setMessages((prev) => [...prev, botMessage]);
      if (!isOpen) {
        onUnreadChange?.((count) => count + 1);
      }
      setTimeout(() => {
        bodyRef.current?.scrollTo({ top: bodyRef.current.scrollHeight, behavior: "smooth" });
      }, 50);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          sender: "bot",
          text: `Something went wrong while calling the example chat API. ${error?.message || ""}`.trim(),
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          read: isOpen,
        },
      ]);
    } finally {
      setIsTyping(false);
    }
  };

  const handleQuickAction = (msg) => {
    handleSend(msg);
  };

  const startDrag = (e) => {
    if (e.target.closest("[data-nodrag='true']")) return;
    dragDataRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      originalX: position.x,
      originalY: position.y,
    };
    document.addEventListener("mousemove", onDrag);
    document.addEventListener("mouseup", stopDrag);
  };

  const onDrag = (e) => {
    if (!dragDataRef.current) return;
    const dx = e.clientX - dragDataRef.current.startX;
    const dy = e.clientY - dragDataRef.current.startY;
    const nextX = Math.min(Math.max(EDGE, dragDataRef.current.originalX + dx), window.innerWidth - size.width - EDGE);
    const nextY = Math.min(Math.max(EDGE, dragDataRef.current.originalY + dy), window.innerHeight - size.height - EDGE);
    setPosition({ x: nextX, y: nextY });
  };

  const stopDrag = () => {
    dragDataRef.current = null;
    document.removeEventListener("mousemove", onDrag);
    document.removeEventListener("mouseup", stopDrag);
  };

  const startResize = (e) => {
    e.preventDefault();
    e.stopPropagation();
    resizeDataRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      width: size.width,
      height: size.height,
    };
    document.addEventListener("mousemove", onResize);
    document.addEventListener("mouseup", stopResize);
  };

  const onResize = (e) => {
    if (!resizeDataRef.current) return;
    const nextWidth = Math.min(
      Math.max(MIN_W, resizeDataRef.current.width + (e.clientX - resizeDataRef.current.startX)),
      MAX_W
    );
    const nextHeight = Math.min(
      Math.max(MIN_H, resizeDataRef.current.height + (e.clientY - resizeDataRef.current.startY)),
      MAX_H
    );
    setSize({ width: nextWidth, height: nextHeight });
  };

  const stopResize = () => {
    resizeDataRef.current = null;
    document.removeEventListener("mousemove", onResize);
    document.removeEventListener("mouseup", stopResize);
  };

  if (!isOpen) return null;

  return (
    <div
      ref={boxRef}
      className="fixed bg-white rounded-2xl shadow-2xl flex flex-col overflow-hidden border z-[9999] pointer-events-auto"
      style={{
        width: size.width,
        height: isMinimized ? "auto" : size.height,
        left: position.x,
        top: position.y,
      }}
    >
      <div
        className="bg-purple-900 text-white px-4 py-3 flex items-center justify-between shrink-0 cursor-move"
        onMouseDown={startDrag}
      >
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 bg-purple-600 rounded-full flex items-center justify-center text-lg">🤖</div>
          <div>
            <h1 className="font-bold text-sm leading-tight">Example Chat UI</h1>
            <p className="text-[11px] text-purple-100">Framework starter surface</p>
          </div>
        </div>

        <div className="flex items-center gap-2" data-nodrag="true">
          <button
            type="button"
            title="Search messages"
            onClick={() => setSearchOpen((v) => !v)}
            className={`w-7 h-7 flex items-center justify-center rounded-full transition ${searchOpen ? "bg-purple-600 text-white" : "hover:bg-purple-700 text-white/80 hover:text-white"}`}
          >
            <FiSearch />
          </button>
          <button
            type="button"
            title={isMinimized ? "Expand" : "Minimize"}
            onClick={() => setIsMinimized((v) => !v)}
            className="w-7 h-7 flex items-center justify-center rounded-full hover:bg-purple-700 text-white/80 hover:text-white transition"
          >
            <FiChevronDown className={`transition-transform ${isMinimized ? "rotate-180" : ""}`} />
          </button>
          <button
            type="button"
            title="Close"
            onClick={onClose}
            className="w-7 h-7 flex items-center justify-center rounded-full hover:bg-purple-700 text-white/80 hover:text-white transition"
          >
            <FiX />
          </button>
        </div>
      </div>

      {searchOpen && !isMinimized && (
        <div className="bg-purple-800 px-3 py-2 flex items-center gap-2 shrink-0">
          <FiSearch className="text-white/60 text-sm shrink-0" />
          <input
            ref={searchInputRef}
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Search this chat"
            className="flex-1 bg-transparent text-white text-xs placeholder-white/50 outline-none"
          />
          <span className="text-white/60 text-xs shrink-0">
            {matchIds.length ? `${searchIdx + 1}/${matchIds.length}` : "0/0"}
          </span>
          <button onClick={handleSearchNext} className="text-white/70 hover:text-white text-xs px-1">↓</button>
          <button onClick={() => setSearchOpen(false)} className="text-white/60 hover:text-white ml-1">
            <FiX size={14} />
          </button>
        </div>
      )}

      {!isMinimized && (
        <>
          <div ref={bodyRef} className="flex-1 overflow-y-auto bg-[#faf8fe]">
            {messages.length === 0 ? (
              <WelcomeCard userName={user?.fullName} onQuickAction={handleQuickAction} />
            ) : (
              <div className="px-4 py-4 space-y-4">
                {messages.map((m) => (
                  <div key={m.id} id={`msg-${m.id}`}>
                    <Message message={m} highlight={matchIds[searchIdx] === m.id && !!searchTerm} />
                  </div>
                ))}
                {isTyping && (
                  <div className="flex items-center gap-2 text-gray-400 text-sm">
                    <div className="w-7 h-7 bg-purple-100 rounded-full flex items-center justify-center text-sm">🤖</div>
                    <div className="bg-white border border-purple-100 rounded-2xl rounded-bl-none px-3 py-2 shadow flex gap-1">
                      <span className="w-2 h-2 bg-purple-300 rounded-full animate-bounce [animation-delay:-0.3s]" />
                      <span className="w-2 h-2 bg-purple-300 rounded-full animate-bounce [animation-delay:-0.15s]" />
                      <span className="w-2 h-2 bg-purple-300 rounded-full animate-bounce" />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="shrink-0" style={{ cursor: "default" }}>
            <ChatInput onSend={handleSend} disabled={isTyping} isTyping={isTyping} />
          </div>

          <button
            type="button"
            title="Resize"
            onMouseDown={startResize}
            className="absolute bottom-2 right-2 w-4 h-4 text-purple-500 cursor-se-resize"
          >
            ◢
          </button>
        </>
      )}
    </div>
  );
}
