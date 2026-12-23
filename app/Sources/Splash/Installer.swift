import Darwin
import Foundation
import Observation

enum ModelComponent: String, Codable, Sendable {
    case draft, lora

    var title: String {
        switch self {
        case .draft: "Draft Model"
        case .lora: "LoRA Adapter"
        }
    }
}

struct InstalledComponent: Codable, Equatable, Sendable {
    let kind: ModelComponent
    let repo: String
    let path: String
}

/// Downloads, checks and removes models, one at a time, with the installer `splash serve` runs.
@MainActor @Observable
final class Installer {
    /// Of one repository, in bytes.
    struct Progress: Decodable, Equatable {
        let repo: String
        let done: Int64
        let total: Int64

        var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }
    }

    struct Failure: Decodable, Equatable {
        /// "not_found", "offline", "interrupted", "auth", "gated" and "disk" are worded by the app;
        /// any other shows `message`.
        let kind: String?
        let message: String
        /// Bytes, only for a disk found too small before the download (install/hub.py _require_room).
        var needed: Int64?
        var available: Int64?
        /// For access refused, the Hub's status, whether a token went with the request, and of a
        /// model whose license is to be accepted first the page to do so on (`failure_details` in
        /// `install/hub.py`).
        var status: Int?
        var signed_in: Bool?
        var page: URL?

        init(kind: String?, message: String, needed: Int64? = nil, available: Int64? = nil,
             status: Int? = nil, signed_in: Bool? = nil, page: URL? = nil) {
            self.kind = kind
            self.message = message
            self.needed = needed
            self.available = available
            self.status = status
            self.signed_in = signed_in
            self.page = page
        }

        /// The failure a line of the installer's output reports, if it is an error event.
        init?(line: String) {
            guard let failure: Failure = Installer.event("error", in: line) else { return nil }
            self = failure
        }
    }

    /// Access that Hugging Face refused, for the user to accept a license or to sign in
    /// (`RefusalRow`).
    struct Refusal: Equatable {
        /// Where the license is accepted, where that is what it lacks.
        let page: URL?
        let status: Int
        let signedIn: Bool
        /// Whose token it was asked for with.
        let access: HubAccess

        init?(_ failure: Failure, with access: HubAccess) {
            guard let status = failure.status, let signedIn = failure.signed_in else { return nil }
            (page, self.status, self.signedIn, self.access) = (failure.page, status, signedIn, access)
        }
    }

    /// What a check for updates found (`prepared`, install/upstream.py).
    enum Outcome: String, Decodable {
        case updated
        case upToDate = "up_to_date"
        /// Hugging Face didn't answer, or wasn't asked (HF_HUB_OFFLINE).
        case unreachable
        /// The update couldn't be installed, and the installed version stays.
        case kept

        /// The outcome a line of the installer's output reports, if it is a `prepared` event.
        init?(line: String) {
            struct Event: Decodable { let outcome: Outcome }
            guard let event: Event = Installer.event("prepared", in: line) else { return nil }
            self = event.outcome
        }
    }

    /// A line of its output, by the `event` it names (install/models.py, `--json-progress`); nil for any other.
    enum Event: Decodable, Equatable {
        case download(Progress), error(Failure), prepared(Outcome), component(InstalledComponent), removed(bytes: Int64)

        private enum Keys: CodingKey { case event, outcome, bytes }

        init(from decoder: any Decoder) throws {
            let line = try decoder.container(keyedBy: Keys.self)
            switch try line.decode(String.self, forKey: .event) {
            case "download": self = .download(try Progress(from: decoder))
            case "error": self = .error(try Failure(from: decoder))
            case "prepared": self = .prepared(try line.decode(Outcome.self, forKey: .outcome))
            case "component": self = .component(try InstalledComponent(from: decoder))
            case "removed": self = .removed(bytes: try line.decode(Int64.self, forKey: .bytes))
            case let other: throw DecodingError.dataCorruptedError(forKey: .event, in: line, debugDescription: other)
            }
        }

        init?(line: String) {
            guard line.hasPrefix("{"), let event = try? JSONDecoder().decode(Event.self, from: Data(line.utf8)) else { return nil }
            self = event
        }
    }

    private struct Named: Decodable { let event: String }

    /// What a line of the installer's output reports, if it is its JSON event `name`.
    nonisolated private static func event<Event: Decodable>(_ name: String, in line: String) -> Event? {
        let data = Data(line.utf8)
        guard line.hasPrefix("{"), (try? JSONDecoder().decode(Named.self, from: data))?.event == name else { return nil }
        return try? JSONDecoder().decode(Event.self, from: data)
    }

    /// The bytes a line of the installer's output says a removal freed, if it is a `removed` event.
    nonisolated static func freed(line: String) -> Int64? {
        struct Event: Decodable { let bytes: Int64 }
        let event: Event? = Installer.event("removed", in: line)
        return event?.bytes
    }

    enum Result: Equatable {
        case checked(Outcome)
        /// Zero where its files weren’t found, or other models or tools may use them.
        case deleted(freed: Int64)
    }

    /// `done` tells whether it did what was asked.
    nonisolated static func words(_ result: Result, name: String) -> (title: String, detail: String, done: Bool) {
        switch result {
        case .checked(.updated): ("\(name) is updated", "Its next start uses the new files.", true)
        case .checked(.upToDate): ("\(name) is up to date", "Hugging Face has nothing newer.", true)
        case .checked(.unreachable): ("Splash couldn’t check \(name) for updates", "Hugging Face was not reachable.", false)
        case .checked(.kept): ("Splash couldn’t update \(name)", "It kept the installed version.", false)
        case .deleted(let freed) where freed > 0: ("Deleted \(name)", "Freed \(Format.size(freed)).", true)
        case .deleted: ("Deleted \(name)", "It freed no space: its files weren’t found, or other models or tools may use them.", true)
        }
    }

    /// A failure installing `model`, in words a user can act on; access refused has its own
    /// (`Refusal.remedy`). A disk without room is worded for the model asked for, whichever of its
    /// repositories was downloading, its draft's first: by its figures, where the check before the
    /// download found it; without, where the disk filled during it.
    nonisolated static func problem(_ failure: Failure, model: String) -> String {
        let name = model.split(separator: ":")[0]
        switch failure.kind {
        case "disk":
            if let needed = failure.needed, let available = failure.available {
                return "It needs \(Format.size(needed)) of disk space, \(Format.size(needed - available)) more than is free. "
                    + "Free some space, then try again."
            }
            return "The disk is full. Free some space, then try again."
        case "not_found":
            return "Hugging Face has no public model named \(name). Check the name, then try again."
        case "offline":
            return "Splash couldn’t reach Hugging Face. Check the internet connection, then try again."
        case "interrupted":
            return "The connection to Hugging Face dropped during the download. Check the internet connection, then try again."
        case "auth":
            return "Hugging Face refused access to \(name). Sign in with an account that can read it (hf auth login) and, "
                + "if the model asks, accept its terms at huggingface.co/\(name), then try again."
        default:
            return failure.message
        }
    }

    enum Work: Equatable {
        /// With what so many `steps` of an image or video model need.
        case download(steps: Int? = nil), check, removal
        case component(ModelComponent, model: String)

        var isDownload: Bool {
            switch self {
            case .download, .component: true
            case .check, .removal: false
            }
        }

        func phrase(_ name: String, downloading: Bool) -> String {
            switch self {
            case .download: "Downloading \(name)"
            case .component(let kind, _): "Downloading \(name) (\(kind.title))"
            case .check: downloading ? "Downloading \(name)" : "Checking \(name) for updates"
            case .removal: "Deleting \(name)"
            }
        }

        /// That it failed at `model`, by the `names` to show for models.
        func failure(_ model: String, names: (String) -> String) -> String {
            switch self {
            case .download: "\(names(model)) couldn’t download"
            case .component(_, let target): "Couldn’t download \(model) for \(names(target))"
            case .check: "Splash couldn’t check \(names(model)) for updates"
            case .removal: "Splash couldn’t delete \(names(model))"
            }
        }
    }

    /// What one run of the installer does, and what came of it; a class, so that its progress redraws only what shows that.
    @MainActor @Observable
    fileprivate final class Run {
        let model: String
        let work: Work
        /// The model's own files only: the draft downloads first and has `draftProgress`.
        var progress: Progress?
        var draftProgress: Progress?
        var began: (date: Date, done: Int64)?
        /// The last event but a download's.
        var report: Event?
        var cancelled = false
        /// Whose token the installer got, for what the app says of a refusal.
        var access = HubAccess()
        /// Once it has ended.
        var failure: (model: String, message: String, refusal: Refusal?)?
        var finished: (model: String, result: Result)?

        init(_ model: String, _ work: Work) {
            self.model = model
            self.work = work
        }

        func take(_ event: Event) {
            switch event {
            case .download(let own) where own.repo == model.split(separator: ":")[0]:
                if began == nil { began = (.now, own.done) }
                progress = own
            case .download(let draft): draftProgress = draft
            default: report = event
            }
        }
    }

    /// The run under way, or the last one until it is dismissed.
    private var run: Run?
    private var underWay: Run? { running ? run : nil }

    var running: Bool { child != nil }
    var work: Work { run?.work ?? .download() }
    var model: String? { underWay?.model }
    var progress: Progress? { underWay?.progress }
    var draftProgress: Progress? { underWay?.draftProgress }
    var failure: (model: String, message: String, refusal: Refusal?)? { run?.failure }
    var finished: (model: String, result: Result)? { run?.finished }

    @ObservationIgnored var installed: (String) -> Void = { _ in }
    /// The target model and the folder, only after a successful exit.
    @ObservationIgnored var componentInstalled: (String, InstalledComponent) -> Void = { _, _ in }
    /// The model's ID once its removal is confirmed, else nil.
    @ObservationIgnored var changed: (String?) -> Void = { _ in }

    let log: URL
    private let runtime: Runtime
    private var child: ChildProcess?
    /// A leftover download gets SIGINT, on which it removes its temporary files.
    let record: ChildRecord
    private var activity: NSObjectProtocol?

    init(runtime: Runtime, log: URL, defaults: UserDefaults) {
        self.runtime = runtime
        self.log = log
        record = ChildRecord(defaults: defaults, key: Preference.installerPID, stop: SIGINT, killAfter: .seconds(20))
    }

    var remaining: Duration? {
        guard let progress, let began = run?.began, progress.done > began.done else { return nil }
        let elapsed = Date.now.timeIntervalSince(began.date)
        guard elapsed >= 5 else { return nil }
        return .seconds(Double(progress.total - progress.done) * elapsed / Double(progress.done - began.done))
    }

    /// Downloads `model`, or checks it for updates (`Work`).
    func start(_ model: String, _ work: Work = .download(), textOnly: Bool = false) {
        launch(model, work, textOnly: textOnly, parts: [])
    }

    /// The installer's own name for `start`, as the page and the generation rows call it.
    func install(_ model: String, _ work: Work = .download(), textOnly: Bool = false) {
        start(model, work, textOnly: textOnly)
    }

    /// Removes `model`, an installed one, with the files of it that no other installation uses
    /// (`install/models.py remove`), which a server serving it refuses. The models `parts`, which
    /// are of use with it alone, go with it, or where one can't, as while it generates, all stay.
    func remove(_ model: String, with parts: [String] = [], textOnly: Bool = false) {
        launch(model, .removal, textOnly: textOnly, parts: parts)
    }

    private func launch(_ model: String, _ work: Work, textOnly: Bool, parts: [String]) {
        guard !running else { return }
        let current = Run(model, work)
        run = current
        resetLog(log)
        do {
            let command = switch work {
            case .download(let steps): runtime.installCommand(model, textOnly: textOnly, steps: steps)
            case .check: runtime.installCommand(model, textOnly: textOnly)
            case .removal: runtime.removeCommand(model, with: parts, textOnly: textOnly)
            case .component(let kind, _): runtime.componentCommand(kind, repo: model)
            }
            let removed = work == .removal ? runtime.trackRemoval(model) : nil
            var environment = runtime.environment
            if work != .removal { (environment, current.access) = runtime.hubAccess() }
            child = try record.start(
                command,
                environment: environment,
                log: log,
                line: { [weak self] in Event(line: $0).map { self?.run?.take($0) } },
                exited: { [weak self] in self?.exited($0, unlinked: removed) }
            )
        } catch {
            current.failure = (model, "Splash couldn’t start: \(error.localizedDescription)", nil)
            return
        }
        guard work != .removal else { return }
        activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled], reason: "Downloading \(model)")
    }

    /// SIGINT, then SIGKILL after 5 s; finished files stay in the Hugging Face cache for the next download.
    func cancel() {
        guard let child else { return }
        run?.cancelled = true
        child.stop(SIGINT, killAfter: .seconds(5))
    }

    /// Takes away what the last run came to.
    func dismiss() {
        if !running { run = nil }
    }

    /// Clears a failure the user has read.
    func dismissFailure() {
        guard !running else { return }
        run?.failure = nil
        if run?.finished == nil { run = nil }
    }

    /// Stops the download an earlier launch left running; its record stays until it has ended.
    func stopLeftover(stopping: () -> Void = {}) async {
        await record.stopLeftover(olderApps: runtime.runsInstaller, stopping: stopping)
    }

    private func exited(_ status: Int32, unlinked: (() -> Bool)?) {
        child = nil
        activity.map(ProcessInfo.processInfo.endActivity)
        activity = nil
        guard let run else { return }
        let model = run.model
        // A failure after the unlink still forgets the selection.
        if run.work == .removal { changed(status == 0 || unlinked?() == true ? model : nil) }
        if status == 0 {
            switch (run.work, run.report) {
            case (.download, _): installed(model)
            case (.component, _) where run.cancelled: break
            case (.component(let kind, let target), .component(let component))
                where component.kind == kind && component.repo == model && component.path.hasPrefix("/"):
                componentInstalled(target, component)
            case (.component, _): run.failure = (model, "The download did not return a folder for this selection.", nil)
            case (.check, let report):
                if case .prepared(let outcome) = report { run.finished = (model, .checked(outcome)) }
                changed(nil)
            case (.removal, .removed(let bytes)): run.finished = (model, .deleted(freed: bytes))
            case (.removal, _): break
            }
        } else if !run.cancelled {
            let failure: Failure? = if case .error(let failure) = run.report { failure } else { nil }
            let message = failure.map { Self.problem($0, model: model) } ?? "It stopped unexpectedly. The log has the details."
            run.failure = (model, message, failure.flatMap { Refusal($0, with: run.access) })
        }
        // What a download got until it stopped is no longer to download.
        if status != 0, run.work != .removal { changed(nil) }
    }
}
