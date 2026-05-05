import { useEffect, useMemo, useState } from "react";
import {
  FiBookOpen,
  FiCode,
  FiGitBranch,
  FiLayers,
  FiMessageSquare,
  FiSettings,
  FiZap,
  FiCheckCircle,
  FiChevronRight,
} from "react-icons/fi";
import banner1 from "../assets/c1.png";
import banner2 from "../assets/c2.png";
import banner3 from "../assets/c3.png";
import Chatbot from "../components/Chatbot";

export default function Home() {
  const banners = useMemo(
    () => [
      { src: banner1, alt: "Framework banner 1" },
      { src: banner2, alt: "Framework banner 2" },
      { src: banner3, alt: "Framework banner 3" },
    ],
    []
  );

  const [active, setActive] = useState(0);
  const [chatOpen, setChatOpen] = useState(false);
  const [unread, setUnread] = useState(0);

  useEffect(() => {
    if (banners.length <= 1) return;
    const interval = setInterval(() => {
      setActive((prev) => (prev + 1) % banners.length);
    }, 4000);
    return () => clearInterval(interval);
  }, [banners.length]);

  const cards = [
    {
      title: "Example Tools",
      body: "Register sample or project-specific tools in the shared tool registry.",
      icon: <FiSettings className="text-xl text-red-600" />,
    },
    {
      title: "Example Clients",
      body: "Connect mock services, SaaS APIs, or internal systems behind clean wrappers.",
      icon: <FiLayers className="text-xl text-red-600" />,
    },
    {
      title: "Example Nodes",
      body: "Route requests through node-level orchestration without hardcoding one business domain.",
      icon: <FiGitBranch className="text-xl text-red-600" />,
    },
    {
      title: "Chat Surface",
      body: "Use the floating example chat UI as a starter and replace it with your own experience.",
      icon: <FiMessageSquare className="text-xl text-red-600" />,
    },
    {
      title: "Project Docs",
      body: "Folder-level READMEs now explain where to plug in clients, tools, and orchestration logic.",
      icon: <FiBookOpen className="text-xl text-red-600" />,
    },
    {
      title: "Framework Flow",
      body: "Message -> route -> node -> tool -> client -> result is demonstrated in the included example.",
      icon: <FiCode className="text-xl text-red-600" />,
    },
  ];

  const steps = [
    {
      title: "Wire your first client",
      description: "Copy the example client and point it at your own API, DB, or service layer.",
      tag: "Step 1",
    },
    {
      title: "Register a project tool",
      description: "Add a structured tool that turns user intent into clean data retrieval.",
      tag: "Step 2",
    },
    {
      title: "Add a custom node",
      description: "Create a node that invokes your tool and writes intermediate results into state.",
      tag: "Step 3",
    },
    {
      title: "Refine the UI",
      description: "Replace the example copy, dashboard cards, and chat prompts with your real product voice.",
      tag: "Step 4",
    },
  ];

  const highlights = [
    "Backend scaffold is domain-agnostic.",
    "Example orchestration slice is included.",
    "Generic integration env names are ready.",
    "UI is now framed as replaceable starter content.",
  ];

  return (
    <div className="space-y-6">
      <section className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-[#2f1847] via-[#55306f] to-[#a86a44] text-white shadow-xl">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_right,rgba(255,255,255,0.22),transparent_35%),radial-gradient(circle_at_bottom_left,rgba(255,255,255,0.12),transparent_30%)]" />
        <div className="relative grid gap-6 lg:grid-cols-[1.4fr_0.8fr] p-8 lg:p-10 items-center">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3 py-1 text-xs font-semibold tracking-wide uppercase">
              <FiZap />
              Example Starter UI
            </div>
            <h1 className="mt-4 text-3xl lg:text-4xl font-bold leading-tight">
              Enterprise chatbot framework with an example frontend shell
            </h1>
            <p className="mt-4 max-w-2xl text-sm lg:text-base text-white/85 leading-7">
              This dashboard is intentionally example-scoped. It shows how a new
              team can present framework capabilities before replacing the copy,
              cards, flows, and branding with a project-specific experience.
            </p>
            <div className="mt-6 flex flex-wrap gap-3">
              <button
                onClick={() => setChatOpen(true)}
                className="rounded-2xl bg-white text-[#3e2458] px-5 py-3 font-semibold shadow-lg hover:bg-[#f8f3ff] transition"
              >
                Open example chat
              </button>
              <div className="rounded-2xl border border-white/20 px-5 py-3 text-sm text-white/85">
                Replace this page when your real product UI is ready
              </div>
            </div>
          </div>

          <div className="rounded-3xl bg-white/10 backdrop-blur-sm p-4 border border-white/15">
            <div className="relative aspect-[4/3] overflow-hidden rounded-2xl">
              {banners.map((banner, idx) => (
                <img
                  key={banner.alt}
                  src={banner.src}
                  alt={banner.alt}
                  className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-700 ${idx === active ? "opacity-100" : "opacity-0"}`}
                />
              ))}
            </div>
            <div className="mt-4 flex items-center justify-between">
              <p className="text-sm text-white/80">Example visuals only</p>
              <div className="flex gap-2">
                {banners.map((_, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => setActive(i)}
                    className={`transition-all duration-300 ${i === active ? "w-6 h-2 bg-white rounded-full shadow" : "w-2 h-2 bg-white/60 rounded-full hover:bg-white"}`}
                  />
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-stretch">
        {cards.map((card) => (
          <div key={card.title} className="bg-white rounded-2xl shadow p-5 border border-gray-100 h-full">
            <div className="flex items-start gap-3 h-full">
              <div className="w-11 h-11 shrink-0 rounded-xl bg-red-50 flex items-center justify-center">
                {card.icon}
              </div>
              <div>
                <div className="font-semibold text-gray-900">{card.title}</div>
                <p className="mt-2 text-sm text-gray-600 leading-6">{card.body}</p>
              </div>
            </div>
          </div>
        ))}
      </section>

      <section className="grid grid-cols-1 xl:grid-cols-[1.1fr_0.9fr] gap-6">
        <div className="bg-white rounded-2xl shadow border border-indigo-200 p-5">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-lg font-semibold text-gray-900">Suggested onboarding path</h2>
              <p className="text-sm text-gray-500 mt-1">
                Example-only steps for teams adopting this framework.
              </p>
            </div>
            <span className="text-xs font-semibold uppercase tracking-wide text-indigo-600 bg-indigo-50 rounded-full px-3 py-1">
              Replaceable
            </span>
          </div>

          <div className="mt-5 space-y-3">
            {steps.map((step) => (
              <div key={step.title} className="bg-white rounded-xl shadow-sm border border-gray-100 p-4 flex gap-3">
                <div className="w-10 h-10 flex flex-col items-center justify-center rounded-lg bg-gray-50 border border-gray-100">
                  <FiChevronRight className="text-gray-500" />
                </div>
                <div>
                  <div className="font-semibold text-sm text-gray-900">{step.title}</div>
                  <p className="mt-1 text-sm text-gray-600 leading-6">{step.description}</p>
                  <div className="mt-2 inline-flex rounded-full bg-purple-50 text-purple-700 text-xs font-semibold px-2.5 py-1">
                    {step.tag}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-[#22152f] text-white rounded-2xl shadow-xl p-5 flex flex-col">
          <div className="flex items-center gap-3">
            <div className="w-11 h-11 rounded-xl bg-white/10 flex items-center justify-center">
              <FiCheckCircle className="text-xl text-white" />
            </div>
            <div>
              <h2 className="text-lg font-semibold">Framework readiness snapshot</h2>
              <p className="text-sm text-white/70 mt-1">
                A quick summary of what this starter now demonstrates.
              </p>
            </div>
          </div>

          <div className="mt-5 space-y-3">
            {highlights.map((item) => (
              <div key={item} className="rounded-xl border border-white/10 bg-white/5 px-4 py-3 text-sm text-white/85">
                {item}
              </div>
            ))}
          </div>

          <button
            onClick={() => setChatOpen(true)}
            className="mt-auto pt-5 text-left"
          >
            <div className="rounded-2xl bg-white text-[#2f1847] px-4 py-3 font-semibold shadow hover:bg-[#f8f3ff] transition">
              Launch example conversation
            </div>
          </button>
        </div>
      </section>

      <Chatbot
        isOpen={chatOpen}
        onClose={() => setChatOpen(false)}
        onUnreadChange={setUnread}
      />

      {!chatOpen && (
        <button
          type="button"
          onClick={() => setChatOpen(true)}
          className="fixed bottom-6 right-6 z-50 rounded-full bg-purple-700 text-white px-5 py-3 shadow-2xl hover:bg-purple-800 transition flex items-center gap-3"
        >
          <FiMessageSquare />
          Example Chat
          {unread > 0 && (
            <span className="rounded-full bg-white text-purple-700 text-xs font-bold min-w-5 h-5 px-1 flex items-center justify-center">
              {unread}
            </span>
          )}
        </button>
      )}
    </div>
  );
}
