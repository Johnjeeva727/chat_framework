import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { loginUser } from "../config/authService";
import { useAuth } from "../context/AuthContext";
import logo from "../assets/logo.png";

export default function Login() {
  const navigate = useNavigate();
  const { login } = useAuth();

  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [showPass, setShowPass] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");

    if (!identifier.trim() || !password.trim()) {
      setError("Please fill in all fields.");
      return;
    }

    setLoading(true);
    const result = await loginUser(identifier, password);
    setLoading(false);

    if (!result.success) {
      setError(result.error);
      return;
    }

    login(result.user);
    navigate("/welcome");
  };

  return (
    <div className="min-h-screen bg-[#f3eef8] flex items-center justify-center px-4">
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        <div className="absolute -top-32 -left-32 w-96 h-96 rounded-full bg-purple-300 opacity-30 blur-3xl" />
        <div className="absolute -bottom-32 -right-32 w-96 h-96 rounded-full bg-[#A86A44] opacity-20 blur-3xl" />
      </div>

      <div className="relative w-full max-w-md">
        <div className="bg-white rounded-2xl shadow-xl px-10 py-10 border border-purple-100">
          <div className="flex flex-col items-center mb-8">
            <div className="w-16 h-16 rounded-2xl bg-[#d8c4e8] flex items-center justify-center shadow-md mb-4">
              <img src={logo} alt="Framework Logo" className="w-10 h-10 object-contain" />
            </div>
            <h1 className="text-2xl font-bold text-purple-700 tracking-tight">Framework Demo UI</h1>
            <p className="text-sm text-gray-500 mt-1">Sign in to the example frontend shell</p>
          </div>

          <hr className="border-t-2 border-[#A86A44] mb-7 w-[60%] mx-auto" />

          <form onSubmit={handleSubmit} className="space-y-5">
            <div>
              <label className="block text-sm font-semibold text-gray-700 mb-1.5">
                Username or Email
              </label>
              <input
                type="text"
                value={identifier}
                onChange={(e) => setIdentifier(e.target.value)}
                placeholder="Enter your example username or email"
                className="w-full border border-gray-300 rounded-lg px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-purple-400 focus:border-transparent transition"
                autoComplete="username"
              />
            </div>

            <div>
              <label className="block text-sm font-semibold text-gray-700 mb-1.5">
                Password
              </label>
              <div className="relative">
                <input
                  type={showPass ? "text" : "password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="w-full border border-gray-300 rounded-lg px-4 py-2.5 text-sm pr-12 focus:outline-none focus:ring-2 focus:ring-purple-400 focus:border-transparent transition"
                  autoComplete="current-password"
                />
                <button
                  type="button"
                  onClick={() => setShowPass((p) => !p)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-400 hover:text-purple-600 text-xs font-semibold select-none"
                >
                  {showPass ? "HIDE" : "SHOW"}
                </button>
              </div>
            </div>

            {error && (
              <div className="bg-red-50 border border-red-200 text-red-600 text-sm rounded-lg px-4 py-2.5">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full bg-purple-600 hover:bg-purple-700 disabled:bg-purple-300 text-white font-semibold rounded-lg py-2.5 text-sm transition duration-200 flex items-center justify-center gap-2"
            >
              {loading ? "Signing in..." : "Enter Example Dashboard"}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
