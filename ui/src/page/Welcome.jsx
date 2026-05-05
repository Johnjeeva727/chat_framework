import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import logo from "../assets/logo.png";

export default function Welcome() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [countdown, setCountdown] = useState(4);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const t = setTimeout(() => setVisible(true), 50);
    return () => clearTimeout(t);
  }, []);

  useEffect(() => {
    if (countdown === 0) {
      navigate("/");
      return;
    }
    const t = setTimeout(() => setCountdown((c) => c - 1), 1000);
    return () => clearTimeout(t);
  }, [countdown, navigate]);

  const firstName = user?.fullName?.split(" ")[0] ?? "Builder";
  const initials = user?.fullName
    ?.split(" ")
    .map((w) => w[0])
    .join("")
    .toUpperCase()
    .slice(0, 2) ?? "FW";

  return (
    <div className="min-h-screen bg-[#f3eef8] flex items-center justify-center px-4">
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        <div className="absolute -top-32 -left-32 w-96 h-96 rounded-full bg-purple-300 opacity-30 blur-3xl" />
        <div className="absolute -bottom-32 -right-32 w-96 h-96 rounded-full bg-[#A86A44] opacity-20 blur-3xl" />
      </div>

      <div
        className="relative w-full max-w-md transition-all duration-700"
        style={{ opacity: visible ? 1 : 0, transform: visible ? "translateY(0)" : "translateY(24px)" }}
      >
        <div className="bg-white rounded-2xl shadow-xl px-10 py-12 border border-purple-100 text-center">
          <div className="flex justify-center mb-5">
            <div className="w-14 h-14 rounded-2xl bg-[#d8c4e8] flex items-center justify-center shadow">
              <img src={logo} alt="Framework Logo" className="w-9 h-9 object-contain" />
            </div>
          </div>

          <div className="mx-auto w-20 h-20 rounded-full bg-gradient-to-br from-purple-400 to-purple-700 flex items-center justify-center text-white text-2xl font-bold shadow-lg mb-5">
            {initials}
          </div>

          <h1 className="text-2xl font-bold text-gray-900">
            Welcome, <span className="text-purple-700">{firstName}</span>
          </h1>
          <p className="text-sm text-gray-500 mt-1">
            This example frontend is ready for your project-specific customization.
          </p>

          <hr className="border-t-2 border-[#A86A44] my-5 w-[50%] mx-auto" />

          <div className="bg-[#f3eef8] rounded-xl px-5 py-4 text-left space-y-2 mb-6">
            <Row label="Session User" value={user?.fullName} />
            <Row label="Email" value={user?.email} />
            <Row label="Example Note" value="Replace this welcome screen with your product onboarding flow." />
          </div>

          <p className="text-sm text-gray-500 mb-4">
            Redirecting to the example dashboard in{" "}
            <span className="font-bold text-purple-700">{countdown}s</span>...
          </p>

          <div className="w-full bg-gray-200 rounded-full h-1.5 overflow-hidden">
            <div
              className="h-1.5 bg-purple-600 rounded-full transition-all duration-1000"
              style={{ width: `${((4 - countdown) / 4) * 100}%` }}
            />
          </div>

          <button
            onClick={() => navigate("/")}
            className="mt-5 text-sm text-purple-600 hover:text-purple-800 font-semibold underline underline-offset-2"
          >
            Open Dashboard now →
          </button>
        </div>
      </div>
    </div>
  );
}

function Row({ label, value, mono }) {
  return (
    <div className="flex items-start justify-between gap-2">
      <span className="text-xs font-semibold text-gray-500 shrink-0">{label}</span>
      <span className={`text-xs text-gray-800 text-right break-all ${mono ? "font-mono" : "font-medium"}`}>
        {value ?? "—"}
      </span>
    </div>
  );
}
