import Foundation

/// The coding agents `splash AGENT --port PORT` connects to the served model.
enum Agent: String, CaseIterable, Identifiable {
    case claude, codex, opencode, hermes, pi

    var id: String { rawValue }
    var title: String {
        switch self {
        case .claude: "Claude Code"
        case .codex: "Codex"
        case .opencode: "OpenCode"
        case .hermes: "Hermes"
        case .pi: "Pi"
        }
    }

    /// The command line a terminal types to run the agent on the server at `port`.
    func command(runtime: Runtime, port: Int) -> String {
        runtime.commandLine([rawValue, "--port", String(port)])
    }
}
