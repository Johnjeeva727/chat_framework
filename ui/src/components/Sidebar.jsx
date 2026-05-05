import { NavLink } from "react-router-dom";
import logo from "../assets/logo.png";
import {
  FiHome,
  FiBookOpen,
  FiGitBranch,
  FiLayers,
  FiMessageSquare,
  FiSettings,
  FiTool,
  FiCode,
} from "react-icons/fi";

const sections = [
  { icon: <FiBookOpen />, label: "Example Docs" },
  { icon: <FiTool />, label: "Example Tools" },
  { icon: <FiLayers />, label: "Example Clients" },
  { icon: <FiGitBranch />, label: "Example Nodes" },
  { icon: <FiMessageSquare />, label: "Chat Surface" },
  { icon: <FiCode />, label: "Project Hooks" },
  { icon: <FiSettings />, label: "Replace Me" },
];

const Sidebar = () => {
  const linkClass = ({ isActive }) =>
    `flex items-center gap-3 px-5 py-3 rounded-lg font-medium transition ${
      isActive ? "bg-purple-600 text-white" : "text-gray-800 hover:bg-purple-200"
    }`;

  return (
    <div className="fixed top-0 left-0 w-[240px] h-screen bg-[#d8c4e8] flex flex-col shadow-md">
      <div className="flex items-center gap-3 px-6 pt-6 pb-4">
        <img src={logo} alt="Framework Logo" className="w-8 h-8 object-contain" />
        <span className="text-xl font-bold text-purple-700 drop-shadow-lg">
          Framework UI
        </span>
      </div>

      <hr className="w-[85%] mx-auto border-t-2 border-[#A86A44] mt-1 mb-4" />

      <nav className="flex flex-col gap-2 px-2">
        <NavLink to="/" className={linkClass}>
          <FiHome className="text-lg" />
          <span>Dashboard</span>
        </NavLink>
      </nav>

      <div className="px-4 pt-6 text-[11px] uppercase tracking-[0.2em] text-purple-700/80 font-semibold">
        Example Sections
      </div>

      <div className="mt-3 flex flex-col gap-2 px-2">
        {sections.map((section) => (
          <div
            key={section.label}
            className="flex items-center gap-3 px-5 py-3 rounded-lg text-gray-800 bg-white/30 border border-white/20"
          >
            <span className="text-lg">{section.icon}</span>
            <span className="font-medium">{section.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

export default Sidebar;
