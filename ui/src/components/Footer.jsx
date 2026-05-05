import { FaCircle } from "react-icons/fa";

export default function Footer() {
  return (
    <footer className="bg-white border-t px-6 py-2 text-sm text-gray-600">
      <div className="flex justify-between items-start">
        <div>
          <h3 className="text-purple-700 font-bold text-lg">
            Framework Starter
          </h3>
          <div className="flex gap-12 mt-2 text-gray-700">
            <span>
              Example Dashboard | Example Chat | Example Orchestration | Replaceable UI
            </span>
            <div>
              <span>© 2026 Enterprise Chatbot Framework. Example frontend shell.</span>
            </div>
          </div>
        </div>

        <div className="text-right">
          <div className="flex items-center justify-end gap-2 text-gray-500">
            <span>v1.0.0 |</span>
            <span>Starter Status:</span>
            <FaCircle className="text-green-500 text-[10px]" />
            <span className="text-green-600 font-medium">Ready</span>
          </div>
        </div>
      </div>
    </footer>
  );
}
