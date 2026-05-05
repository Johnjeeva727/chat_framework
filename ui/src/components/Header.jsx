import { useState, useRef, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import profile from "../assets/profile.png";
import { BsBell } from "react-icons/bs";
import { FiLogOut, FiUser, FiChevronDown } from "react-icons/fi";
import { useAuth } from "../context/AuthContext";

export default function Header() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const dropdownRef = useRef(null);

  useEffect(() => {
    function handleClickOutside(e) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) {
        setDropdownOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const handleLogout = () => {
    logout();
    navigate("/login");
  };

  return (
    <>
      <header className="h-[4.77rem] bg-white flex items-center justify-between px-6 shadow-sm">
        <div>
          <div className="text-xs uppercase tracking-[0.2em] text-purple-500 font-semibold">
            Example UI Shell
          </div>
          <div className="text-lg font-semibold text-gray-900">
            Enterprise Chatbot Framework
          </div>
        </div>

        <input
          type="text"
          placeholder="Search example docs, nodes, tools..."
          className="border rounded-lg px-4 py-2 w-80 focus:outline-none"
        />

        <div className="flex items-center gap-4">
          <BsBell />

          <div className="relative" ref={dropdownRef}>
            <button
              type="button"
              onClick={() => setDropdownOpen((p) => !p)}
              className="flex items-center gap-2 hover:bg-gray-50 px-2 py-1 rounded-lg transition"
            >
              <img src={profile} alt="Profile" className="w-10 h-10 rounded-full" />
              <span className="font-medium text-gray-800">
                {user?.fullName ?? "Framework User"}
              </span>
              <FiChevronDown
                className={`text-gray-500 text-sm transition-transform duration-200 ${dropdownOpen ? "rotate-180" : ""}`}
              />
            </button>

            {dropdownOpen && (
              <div className="absolute right-0 mt-2 w-64 bg-white rounded-xl shadow-lg border border-gray-100 z-50 overflow-hidden">
                <div className="px-4 py-3 border-b border-gray-100 bg-[#f3eef8]">
                  <p className="text-sm font-semibold text-gray-900">
                    {user?.fullName ?? "Framework User"}
                  </p>
                  <p className="text-xs text-gray-500 truncate">
                    {user?.email ?? ""}
                  </p>
                  <p className="text-xs text-purple-600 font-medium mt-0.5">
                    Example session profile
                  </p>
                </div>

                <button
                  type="button"
                  className="w-full flex items-center gap-3 px-4 py-2.5 text-sm text-gray-700 hover:bg-gray-50 transition"
                  onClick={() => setDropdownOpen(false)}
                >
                  <FiUser className="text-purple-600" />
                  Session details
                </button>

                <button
                  type="button"
                  onClick={handleLogout}
                  className="w-full flex items-center gap-3 px-4 py-2.5 text-sm text-red-600 hover:bg-red-50 transition border-t border-gray-100"
                >
                  <FiLogOut />
                  Logout
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      <hr className="w-[99%] mx-auto border-t-2 border-[#A86A44]" />
    </>
  );
}
