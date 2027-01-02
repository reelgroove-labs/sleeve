import SwiftUI
import AppKit
import UniformTypeIdentifiers
import ImageIO
import Combine

// Every image task uses the interpreter shipped in this copy of Sleeve.
// Child processes inherit the same isolated environment, including CD OCR.
enum SleeveImageRuntime {
    static func configure(_ process: Process, environment: [String: String] = ProcessInfo.processInfo.environment) throws {
        guard let python = Bundle.main.resourceURL?.appendingPathComponent("ImageRuntime/bin/python3.11"),
              FileManager.default.isExecutableFile(atPath: python.path) else {
            throw NSError(domain: "SleeveImageRuntime", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "The image components are missing. Reinstall Sleeve from the complete download."
            ])
        }
        var env = environment.filter { !$0.key.hasPrefix("PYTHON") && $0.key != "__PYVENV_LAUNCHER__" }
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        env["SLEEVE_IMAGE_PYTHON"] = python.path
        process.executableURL = python
        process.environment = env
    }
}

func durationText(_ interval:TimeInterval)->String {
    let seconds=max(0,Int(interval));let hours=seconds/3600
    return hours>0 ? String(format:"%d:%02d:%02d",hours,(seconds/60)%60,seconds%60) : String(format:"%d:%02d",seconds/60,seconds%60)
}
let supportedExtensions: Set<String> = ["png","jpg","jpeg","tif","tiff","bmp","webp"]
// CD names; vinyl does not use them
let cdParts = ["tray","outside","spine","obi","innersleeve","poster","slipcasefront","slipcaseback","extra"]
    + (1...12).map{String(format:"booklet_%02d",$0)} + (1...6).map{String(format:"extra_%02d",$0)} + (1...4).map{String(format:"inside_%02d",$0)}
let partChoices = ["unknown","front","back","inside","insert","insert_left","insert_right","inlay","sidea","sideb","sidec","sided","cd","cd1","cd2","sticker","labela","labelb","labelc","labeld"] + cdParts
func partLabel(_ value: String) -> String {
    ["unknown":"Unassigned","front":"Front","back":"Back","inside":"Inside","insert":"Insert","insert_left":"Insert Left","insert_right":"Insert Right","inlay":"Inlay","sidea":"Side A","sideb":"Side B","sidec":"Side C","sided":"Side D","cd":"CD","cd1":"CD 1","cd2":"CD 2","sticker":"Sticker","labela":"Label A","labelb":"Label B","labelc":"Label C","labeld":"Label D","tray":"Tray","outside":"Outside","spine":"Spine","obi":"Obi","innersleeve":"Inner Sleeve","poster":"Poster","slipcasefront":"Slipcase Front","slipcaseback":"Slipcase Back","extra":"Extra Print"][value]
        ?? numberedPartLabel(value) ?? value
}
func numberedPartLabel(_ value: String) -> String? {
    for (stem,label) in [("booklet_","Booklet "),("extra_","Extra "),("inside_","Inside ")] where value.hasPrefix(stem) {
        return label + value.dropFirst(stem.count)
    }
    return nil
}
enum WorkMode: String, CaseIterable, Identifiable, Codable {
    case scans, colour, names
    var id: String { rawValue }
    // rawValue is the key saved in projects; title is what the app shows.
    var title: String { switch self {case .scans:return "Process Scans";case .colour:return "Adjust Color";case .names:return "Rename Files"} }
    var icon: String { switch self {case .scans:return "scanner";case .colour:return "slider.horizontal.3";case .names:return "tag"} }
    var caption: String { switch self {case .scans:return "One release · CD and vinyl separately";case .colour:return "Make color copies of the checked images";case .names:return "Check the names and save new copies"} }
}
struct OrientationEvidence: Hashable, Codable {
    var rotate_clockwise: Double?
    var text_tilt_deg: Double?
    var card_tilt_deg: Double?
    var read_upright: [String]?
    var verdict: String?
}
struct MediaItem: Identifiable, Hashable, Codable {
    var id = UUID()
    var url: URL
    var part: String = "unknown"
    var reference = false
    var source: URL? = nil
    var partial = false
    var previousVersion: URL? = nil
    var colourSource:URL? = nil
    var dustSource:URL? = nil
    // Slot in the arrange screen: scans with the same slot form one part together.
    var group:String? = nil
    // Facts route: verdict per part, and with doubt the reason and the choices.
    var verdict:String? = nil
    var why:[String]? = nil
    var choices:[String]? = nil
    var scans:[String]? = nil
    var message:String? = nil
    var applied:String? = nil
    var seamDetails:String? = nil
    var upright: OrientationEvidence? = nil
    var assignmentEvidence: String? = nil
    // Keep an Insert's original position even when a sibling page is absent.
    var occurrence: Int? = nil
    var title: String { url.lastPathComponent }
}
struct NameProposal: Codable, Identifiable {
    var source: String
    var newName: String
    var part: String
    var size: Int64
    var mtime: Int64
    var id: String { source }
}
struct BridgeFile: Decodable { var path: String; var source: String?; var title: String?; var partial: Bool?; var part: String?; var verdict:String?; var why:[String]?; var choices:[String]?; var scans:[String]?; var message:String?; var applied:String?; var seamDetails:String?; var upright:OrientationEvidence?; var assignmentEvidence:String?; var dustSource:String?; var replace:Bool?; var previousVersion:String?; var occurrence:Int? }
struct BridgeEvent: Decodable {
    var event: String
    var message: String?
    var path: String?
    var files: [BridgeFile]?
    var rows: [NameProposal]?
    var fraction: Double?
    var index: Int?
    var total: Int?
    var phase: String?
    var scope:String?
    var unitsDone:Int?
    var unitsTotal:Int?
    var completedParts:Int?
    var activeParts:Int?
    var part:String?
    var partID:String?
    var detail:String?
    var advice: ReleaseAdvice?
    var info: ReleaseInfo?
    var audits: [ImageAudit]?
    var groups: [SuggestedGroup]?
}

struct PartTimer: Identifiable {
    let id:String
    let part:String
    let started:Date
}

final class PipeReader: @unchecked Sendable {
    private let lock = NSLock()
    private var pending = Data()
    let callback: (BridgeEvent) -> Void
    init(callback: @escaping (BridgeEvent) -> Void) { self.callback = callback }
    func accept(_ data: Data) {
        lock.lock(); pending.append(data)
        var lines: [Data] = []
        while let end = pending.firstIndex(of: 10) {
            lines.append(pending.prefix(upTo: end)); pending.removeSubrange(...end)
        }
        lock.unlock()
        for line in lines { if let event = try? JSONDecoder().decode(BridgeEvent.self, from: line) { callback(event) } }
    }
    func finish() { lock.lock();let rest=pending;pending=Data();lock.unlock();if let event=try? JSONDecoder().decode(BridgeEvent.self,from:rest) {callback(event)} }
}

/// Read complete bridge events and finish when the worker exits. A descendant
/// can inherit the pipe and leave it open after the worker has finished.
func startBridgeProcess(_ process: Process, reader: PipeReader,
                        onFinish: @escaping @Sendable (Int32) -> Void) throws {
    let pipe = Pipe()
    let handle = pipe.fileHandleForReading
    let fd = handle.fileDescriptor
    let flags = fcntl(fd, F_GETFL)
    guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) >= 0 else {
        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
    let queue = DispatchQueue(label: "Sleeve.bridge-output", qos: .userInitiated)
    let input = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
    let drain: @Sendable () -> Void = {
        var buffer = [UInt8](repeating: 0, count: 32_768)
        while true {
            let count = buffer.withUnsafeMutableBytes { read(fd, $0.baseAddress, $0.count) }
            if count > 0 {
                reader.accept(Data(buffer.prefix(count)))
            } else if count == 0 || errno != EINTR {
                return
            }
        }
    }
    input.setEventHandler(handler: drain)
    input.setCancelHandler { try? handle.close() }
    process.standardOutput = pipe
    process.standardError = pipe
    process.terminationHandler = { worker in
        let status = worker.terminationStatus
        queue.async {
            drain()
            reader.finish()
            input.cancel()
            onFinish(status)
        }
    }
    input.activate()
    do {
        try process.run()
        try? pipe.fileHandleForWriting.close()
    } catch {
        process.terminationHandler = nil
        input.cancel()
        throw error
    }
}

@MainActor final class StudioModel: ObservableObject {
    @Published var mode: WorkMode = .scans
    @Published var inputs: [MediaItem] = []
    @Published var outputs: [MediaItem] = []
    @Published var selectedID: UUID?
    @Published var showResults = false
    @Published var discogs = "" {didSet{if oldValue != discogs && !restoringProject {linkChanged(from:oldValue)}}}
    @Published var useNames = true
    // Sleeve 0.5.60: own name template (parts joined with _), kept between sessions; empty or default = collection scheme
    static let defaultNameTemplate = "year_title_format_label_country_variant_part"
    // CD: by default the stacking ring stays (only the 16 mm spindle hole transparent); on = the whole transparent centre removed (owner, 29 Nov)
    @Published var removeStackRing = UserDefaults.standard.bool(forKey:"removeStackRing") {didSet{if !restoringProject {UserDefaults.standard.set(removeStackRing,forKey:"removeStackRing")}}}
    @Published var nameTemplate = UserDefaults.standard.string(forKey:"nameTemplate") ?? StudioModel.defaultNameTemplate {didSet{if !restoringProject {UserDefaults.standard.set(nameTemplate,forKey:"nameTemplate")}}}
    @Published var enlargeLabel = true    // user-approved default; stored projects keep their setting
    @Published var lightCorrection = false   // light correction per scanner column; off by default, set per release (Discogs 'transparent' or your choice in the release screen)
    // Fact from the user: CD or vinyl ("auto" = from Discogs, or CD if there is a CD slot).
    @Published var mediaFormat = "auto"
    // Confirmed release (Discogs): data, corrected year and packaging
    @Published var releaseInfo: ReleaseInfo? = nil
    @Published var releaseYear = ""
    @Published var packaging = "auto"
    @Published var releaseLoading = false
    var releaseProcess:Process?
    @Published var releaseStatus = ""
    @Published var releaseConfirmed = false
    // Kept for decoding older projects; scan requests always disable reference colour.
    @Published var useColour = false
    @Published var discovering = false
    @Published var adviceCandidates:[ReleaseCandidate] = []
    @Published var adviceStatus = ""
    @Published var adviceArtist = ""
    @Published var adviceTitle = ""
    @Published var adviceBarcode = ""
    @Published var adviceCatalog = ""
    @Published var adviceFormat = ""
    var adviceProcess:Process?
    var adviceWorkItem:DispatchWorkItem?
    var adviceGeneration=UUID()
    @Published var variant = "" {didSet{if oldValue != variant && !restoringProject {proposals=[]}}}
    @Published var referenceFromDiscogs = true
    @Published var references: [MediaItem] = []
    @Published var referenceURL: URL?
    @Published var processCover: URL?
    @Published var processDisc: URL?
    var usesLocalProcessPhotos: Bool { mediaFormat != "vinyl" && (processCover != nil || processDisc != nil) }
    @Published var strength = 1.0
    @Published var colourLightness = 0.0   // colour panel: Brightness in L points (-10...+10)
    @Published var colourVividness = 1.0   // colour panel: Saturation as a factor (0.8...1.3)
    @Published var reduceReflections = false
    @Published var reflectionMaterial = "black"
    @Published var colourScope = "vinyl"
    @Published var colourBatch = false // Older saved projects.
    @Published var colourSelection:Set<UUID> = []
    var activeColourSourcePaths:Set<String> = []
    var activeColourOutputPaths:Set<String> = []
    @Published var proposals: [NameProposal] = []
    @Published var outputFolder: URL?
    @Published var lastJobFolder: URL?
    var interruptedScan: StudioProject?
    var interruptedScanURL: URL?
    var interruptedScanRevision: String?
    var canResumeScan: Bool { mode == .scans && scanCheckpointExists(lastJobFolder) }
    @Published var measuredProgress: Double?
    @Published var currentPart: Int?
    @Published var totalParts: Int?
    @Published var progressPhase = ""
    @Published var phaseStartedAt:Date?
    @Published var lastProgressAt:Date?
    @Published var progressUnitsDone:Int?
    @Published var progressUnitsTotal:Int?
    @Published var partTimers:[PartTimer]=[]
    @Published var activePartCount=1
    var componentPhaseClocks:[Int:(phase:String,date:Date)]=[:]
    var componentDetails:[Int:String]=[:]
    @Published var completedParts=0
    @Published var progressDetail=""
    @Published var busy = false
    @Published var cancelled = false
    @Published var stateText = "Ready to begin"
    @Published var errorMessage: String?
    @Published var logText = ""
    @Published var warnings: [String] = []
    @Published var startedAt: Date?
    @Published var compare = 0.5
    @Published var zoom = 1.0
    @Published var showLog = false
    @Published var demo = false
    @Published var editionTitle = ""
    @Published var projectURL: URL?
    // The exact on-disk project we opened or last saved, never a queue snapshot's date.
    var projectRevision: String?
    var unsavedProjectError: String?
    @Published var projectSaveText = "Not saved yet"
    @Published var projectID = UUID()
    @Published var runs: [StudioRun] = []
    @Published var reviews: [String:ReviewRecord] = [:]
    @Published var queue: [StudioQueueItem] = []
    @Published var recentProjects: [URL] = []
    @Published var queueRunning = false
    @Published var activeQueueID: UUID?
    @Published var panel: StudioPanel?
    @Published var emptySlots: [ScanSlot] = []
    @Published var suggesting = false
    @Published var suggestStatus = ""
    /// Why Sleeve named a stack this way (or gave no name), per slot.
    @Published var slotNotes: [String:String] = [:]
    /// The topic the help window opens at (nil: at the top).
    @Published var helpTopic: String? = nil
    var suggestProcess:Process?
    var showQueue: Bool {get{panel == .queue} set{if newValue{panel = .queue}else if panel == .queue{panel=nil}}}
    var showReview: Bool {get{panel == .review} set{if newValue{panel = .review}else if panel == .review{panel=nil}}}
    @Published var cropTarget: MediaItem?
    @Published var retryTarget: MediaItem?
    var editingSession: StudioEditingSession?
    @Published var reviewBeforeColour: WorkspaceSnapshot?
    var lastEditingWasRetry=false
    var activeScanRecipe: StudioScanRecipe?
    var activeProcessedPaths:[URL]?
    var libraryURL: URL?
    var libraryWritable = true
    var restoringProject = false
    var savingProject = false
    var projectSaveWork: DispatchWorkItem?
    var projectObservation: AnyCancellable?
    private var process: Process?
    private var currentToken = UUID()
    private var reportedError = false
    private var receivedComplete = false
    private(set) var activeAction = ""
    private var activeLogFolder: URL?
    var displayItems: [MediaItem] { mode == .colour ? (showResults ? colourResults : colourCandidates) : (showResults ? outputs : inputs) }
    var selected: MediaItem? { displayItems.first(where: {$0.id == selectedID}) ?? displayItems.first }
    var selectedInput: MediaItem? {
        guard let selected else { return nil }
        if showResults && selected.previousVersion != nil {return selected}
        if showResults, let source = selected.source { return inputs.first(where: {$0.url.resolvingSymlinksInPath().path == source.resolvingSymlinksInPath().path}) }
        return inputs.first(where: {$0.id == selected.id})
    }
    var selectedProposal: NameProposal? { guard let selected else{return nil};return proposals.first(where: {$0.source == selected.url.path || $0.source == selected.source?.path}) }
    var beforeURL: URL? { showResults ? (selected?.previousVersion ?? selected?.source) : nil }
    var inputCount: Int { inputs.filter{!$0.reference}.count }
    var canStart: Bool {
        guard !busy, inputCount > 0, (mode == .colour || outputFolder != nil) else { return false }
        switch mode {
        case .scans:return !suggesting
        case .colour:return reflecting ? reflectionReady : referenceURL != nil && !colourTargets.isEmpty
        case .names:return !proposals.isEmpty
        }
    }
    init(libraryDirectory: URL? = nil) {
        outputFolder=Self.chosenOutputFolder
        libraryURL=(libraryDirectory ?? FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0].appendingPathComponent("com.repriselabs.Sleeve")).appendingPathComponent("StudioLibrary.json")
        initializeLibrary()
    }
    /// The folder you chose as the fixed save folder (if it still exists); otherwise nil: then next to the scans of the release.
    static var chosenOutputFolder:URL? {
        guard let path=UserDefaults.standard.string(forKey:"outputFolder"),FileManager.default.fileExists(atPath:path) else{return nil}
        return URL(fileURLWithPath:path)
    }
    func changeMode(_ newMode: WorkMode) {
        guard !busy,newMode != mode else{return}
        if reviewBeforeColour != nil {
            returnToScanReview()
            if newMode == mode {return}
            showReview=false
        }
        // An interrupted process or rename must keep its inputs, partial results
        // and resume information. Color already falls back to the original input.
        if mode != .colour && outputs.contains(where:{ $0.partial }) {
            errorMessage="Some results are incomplete. Finish processing or start a new release before switching tasks."
            return
        }
        let preferredURL=selected?.url
        cancelReleaseAdvice(clear:true)
        if newMode != mode && !outputs.isEmpty {inputs=mode == .colour ? mergedColourInputs : outputs.map{MediaItem(url:$0.url,part:$0.part,occurrence:$0.occurrence)};outputs=[];proposals=[];stateText="Result images ready for the next step"}
        reduceReflections=false;mode=newMode;showResults=false;selectedID=inputs.first(where:{$0.url==preferredURL})?.id ?? inputs.first?.id;errorMessage=nil;zoom=1
        if newMode == .colour {chooseColourKind(inputs.isEmpty || inputs.contains(where:{$0.part.hasPrefix("side")}) ? "vinyl" : "photo")}
    }
    @discardableResult
    func newEdition() -> Bool {
        guard !busy,saveExistingProject() else{return false}
        cancelReleaseAdvice(clear:true);cancelReleaseLoading();cancelSuggestion()
        reviewBeforeColour=nil;restoringProject=true;defer{restoringProject=false}
        restoreProcessingPreferences()
        panel=nil;projectID=UUID();projectURL=nil;projectRevision=nil;editionTitle="";runs=[];reviews=[:];projectSaveText="Not saved yet"
        reduceReflections=false;errorMessage=nil;logText="";cancelled=false;startedAt=nil;inputs=[];outputs=[];emptySlots=[];suggestStatus="";slotNotes=[:];selectedID=nil;showResults=false;discogs="";variant="";referenceURL=nil;processCover=nil;processDisc=nil;references=[];proposals=[];colourSelection=[];demo=false;stateText="Ready for a new release";lastJobFolder=nil
        releaseInfo=nil;releaseYear="";packaging="auto";releaseConfirmed=false;releaseStatus="";mediaFormat="auto";lightCorrection=false;enlargeLabel=true
        strength=1;colourLightness=0;colourVividness=1   // the colour sliders belong to one record
        outputFolder=Self.chosenOutputFolder   // not the folder of the previous release
        mode = .scans   // a new release always starts at Process Scans (it stayed in Adjust Color)
        return true
    }
    func pickImages() {
        guard !busy else{return}
        let panel=NSOpenPanel();panel.title="Choose the images of one release";panel.allowsMultipleSelection=true;panel.canChooseDirectories=true;panel.canChooseFiles=true
        if panel.runModal() == .OK { addURLs(panel.urls) }
    }
    func addURLs(_ values: [URL]) {
        guard !busy else{return}
        var files:[URL]=[]
        for url in values {
            var isDir: ObjCBool=false
            if FileManager.default.fileExists(atPath:url.path,isDirectory:&isDir),isDir.boolValue {
                files += ((try? FileManager.default.contentsOfDirectory(at:url,includingPropertiesForKeys:nil,options:[.skipsHiddenFiles])) ?? []).filter{supportedExtensions.contains($0.pathExtension.lowercased())}
            } else if supportedExtensions.contains(url.pathExtension.lowercased()) {files.append(url)}
        }
        files=files.map{$0.resolvingSymlinksInPath().standardizedFileURL}.sorted{$0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending}
        guard !files.isEmpty else{errorMessage="This selection contains no supported images.";return}
        if mode == .scans {
            let folders=Set((inputs.map{$0.url}+files).map{$0.deletingLastPathComponent().path})
            guard folders.count<=1 else{errorMessage="Process one release from one source folder. Choose ‘New Release’ first for another folder.";return}
        }
        if mode == .scans && files.contains(where:{file in !inputs.contains(where:{$0.url==file})}) {
            cancelSuggestion()
            suggestStatus=""
        }
        let added=files.filter{file in !inputs.contains(where:{$0.url==file})}
        let folders=Dictionary(grouping:added,by:{$0.deletingLastPathComponent()})
        var layouts:[URL:SavedScanLayout]=[:]
        for (folder,urls) in folders {
            let existing=inputs.filter{$0.url.deletingLastPathComponent()==folder}.map{$0.url.lastPathComponent}
            layouts[folder]=SavedScanLayout(folder:folder,importing:Set(urls.map(\.lastPathComponent)+existing))
        }
        for url in added where !inputs.contains(where:{$0.url==url}) {
            let part=inferredPart(url.lastPathComponent)
            let layout=layouts[url.deletingLastPathComponent()]
            inputs.append(layout?.item(url,inferredPart:part) ?? MediaItem(url:url,part:part))
        }
        if mode == .scans && mediaFormat != "cd" {
            let saved = Set(inputs.compactMap{$0.group}.filter{$0.hasPrefix("saved-")})
            orderInsertSlots(saved.sorted{$0.localizedStandardCompare($1) == .orderedAscending})
        }
        showResults=false;selectedID=inputs.first?.id;proposals=[];demo=false
        if outputFolder==nil {outputFolder=files[0].deletingLastPathComponent()}
        countSources()
        if mode == .colour {resetColourSelection()}
        if mode == .scans {offerReleaseConfirmation()}
        scheduleReleaseAdvice()
    }
    func inferredPart(_ name:String)->String {
        let stem=URL(fileURLWithPath:name).deletingPathExtension().lastPathComponent.lowercased().replacingOccurrences(of:"(?:"+StudioLegacy.colourCopy+#"(?:_\d+)?)+$"#,with:"",options:.regularExpression)
        if let side=stem.range(of:#"_side[abcd]_label(?:_\d+)?$"#,options:.regularExpression) {return "label"+String(stem[side].dropFirst(5).prefix(1))}   // the name of a separate label during processing
        for part in partChoices.sorted(by:{$0.count>$1.count}) where stem.range(of:"_"+part+#"(?:_\d+)?$"#,options:.regularExpression) != nil{return part}
        return "unknown"
    }
    func repairLegacyResultPart(_ value:MediaItem)->MediaItem {
        guard value.partial,value.part=="front",value.url.deletingPathExtension().lastPathComponent.range(of:#"_hoes(?:_\d+)?$"#,options:.regularExpression) != nil else{return value}
        var item=value;item.part="unknown"
        let manifest=value.url.deletingLastPathComponent().appendingPathComponent(StudioLegacy.partsFile)
        if let data=try? Data(contentsOf:manifest),let json=(try? JSONSerialization.jsonObject(with:data)) as? [String:Any],
           let row=(json["files"] as? [[String:Any]])?.first(where:{$0["name"] as? String == value.url.lastPathComponent}),let part=row["part"] as? String,partChoices.contains(part) {item.part=part}
        return item
    }
    func selectList(_ results:Bool) {showResults=results;selectedID=displayItems.first?.id;zoom=1}
    func updateSelectedPart(_ part:String) {
        guard !busy,let item=selectedInput,let i=inputs.firstIndex(where:{$0.id==item.id}) else{return}
        if inputs[i].part != part {inputs[i].occurrence=nil}
        inputs[i].part=part;proposals=[]
    }
    func updateReference(_ value:Bool) {
        guard !busy,let item=selectedInput,let i=inputs.firstIndex(where:{$0.id==item.id}) else{return}
        inputs[i].reference=value;proposals=[];cancelReleaseAdvice(clear:true);countSources()
    }
    func removeSelected() {
        guard !busy,let item=selectedInput else{return}
        inputs.removeAll{$0.id==item.id};selectedID=inputs.first?.id;proposals=[];cancelReleaseAdvice(clear:true);countSources()
    }
    func countSources() {stateText="\(inputCount) source images · \(inputs.filter{$0.reference}.count) references"}
    func chooseOutput() {
        let p=NSOpenPanel();p.title="Choose where new results may go";p.canChooseFiles=false;p.canChooseDirectories=true;p.canCreateDirectories=true
        if p.runModal() == .OK,let url=p.url{outputFolder=url;UserDefaults.standard.set(url.path,forKey:"outputFolder")}
    }
    func chooseProcessPhoto(disc: Bool) {
        guard !busy, !suggesting else { return }
        let panel = NSOpenPanel()
        panel.title = disc ? "Choose an upright CD photo" : "Choose the front cover photo"
        panel.allowedContentTypes = [.image]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        cancelReleaseAdvice(clear: true)
        if disc { processDisc = url }
        else {
            processCover = url
            for slot in slots where slot.part == "unknown" && slotNotes[slot.id] != nil {
                removeSlot(slot.id)
            }
        }
        if mediaFormat == "auto" { chooseScanFormat("cd") }
        else if !disc { suggestWhenFormatIsKnown() }
    }
    func chooseReference() {
        guard !busy else{return}
        let p=NSOpenPanel();p.title="Choose a reference photo";p.allowedContentTypes=[.image];p.allowsMultipleSelection=false
        if p.runModal() == .OK,let url=p.url{referenceURL=url;referenceFromDiscogs=false}
    }
    func revealOutput() {if mode == .colour,showResults,let selected {NSWorkspace.shared.activateFileViewerSelecting([selected.url])} else if let url=lastJobFolder ?? outputFolder{NSWorkspace.shared.open(url)}}
    func openSelected() {if let url=selected?.url{NSWorkspace.shared.open(url)}}
    func loadReferences() {launch(action:"references")}
    func previewNames() {proposals=[];launch(action:"namesPreview")}
    func start() {
        switch mode {
        case .scans:if !suggesting {launch(action:"scan",extra:resumeScanRequest())}
        case .colour:launch(action:"colour")
        case .names:launch(action:"namesApply")
        }
    }
    func decide(_ item:MediaItem,_ choice:String) {
        guard let scans=item.scans,!scans.isEmpty else{errorMessage="This part has no scans recorded; process it again with slots.";return}
        var decision:[String:Any]=["part":item.part,"scans":scans,"choice":choice,"path":item.url.path]
        if item.colourSource != nil {
            decision["colourCopy"]=true
            decision["why"]=item.why ?? []
            decision["choices"]=item.choices ?? []
            decision["seamDetails"]=item.seamDetails
        }
        launch(action:"decide",rowsOverride:[item],extra:decision)
    }
    func cancel() {
        guard let p=process,p.isRunning else{return}
        queueRunning=false;cancelled=true;stateText="Stopping… results already made are kept";p.terminate()
    }
    func loadDemo() {
        guard !busy,let resources=Bundle.main.resourceURL else{return}
        guard newEdition() else{return}
        mode = .colour
        // The colour copy goes next to the image: so never work inside the app itself (that makes Sleeve's signature invalid).
        let folder=(libraryURL?.deletingLastPathComponent() ?? FileManager.default.temporaryDirectory).appendingPathComponent("Samples")
        let image=folder.appendingPathComponent("Sample_sidea.png"),photo=folder.appendingPathComponent("Orange-reference.png")
        do {
            try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
            for target in [image,photo] where !FileManager.default.fileExists(atPath:target.path) {
                try FileManager.default.copyItem(at:resources.appendingPathComponent("Samples/"+target.lastPathComponent),to:target)
            }
        } catch {errorMessage="The sample images couldn't be prepared: "+error.localizedDescription;return}
        inputs=[MediaItem(url:image,part:"sidea")];selectedID=inputs[0].id
        referenceURL=photo;referenceFromDiscogs=false;demo=true
        if outputFolder==nil {outputFolder=FileManager.default.urls(for:.documentDirectory,in:.userDomainMask).first}
        colourScope="vinyl";resetColourSelection()
        stateText="Sample images · nothing has been processed yet"
    }
    func launch(action:String, rowsOverride:[MediaItem]? = nil, extra:[String:Any] = [:]) {
        guard !busy else{return}
        cancelReleaseAdvice()
        guard let resources=Bundle.main.resourceURL else{errorMessage="The app's components aren't available.";return}
        if action != "references" && action != "audit" && (rowsOverride ?? inputs).isEmpty {errorMessage="Add images first.";return}
        if ["scan","namesApply","manualCrop","cdDust","cdSpot"].contains(action) && outputFolder==nil {chooseOutput();guard outputFolder != nil else{return}}
        if action=="references" || action=="namesPreview",discogs.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty {errorMessage="First enter the Discogs link of the right release.";return}
        let rows: [MediaItem]
        if let supplied=rowsOverride {rows=supplied}
        else if action=="audit" {rows=outputs}
        else if action=="colour" {rows=colourTargets} else{rows=inputs}
        if action=="colour" && rows.isEmpty {errorMessage="First check the vinyl sides, or choose one cover.";return}
        let cache=FileManager.default.urls(for:.cachesDirectory,in:.userDomainMask)[0].appendingPathComponent("com.repriselabs.Sleeve/Jobs/"+UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at:cache,withIntermediateDirectories:true)
            let requestRows = rows.map { item -> [String:Any] in
                var row:[String:Any] = ["path":item.url.path,"part":item.part,"reference":item.reference,"partial":item.partial,"source":item.source?.path ?? "","group":item.group ?? ""]
                if item.part=="insert" { row["occurrence"]=item.occurrence }
                return row
            }
            var req: [String:Any] = ["action":action,"inputs":requestRows,"discogs":discogs.trimmingCharacters(in:.whitespacesAndNewlines),"variant":variant,"useNames":useNames,"useColour":false,"strength":strength,"lightness":colourLightness,"vividness":colourVividness,"scope":colourScope,"format":mediaFormat,"year":releaseYear,"packaging":packaging]
            req["labelExpandMM"] = enlargeLabel ? 1 : 0
            if let folder=outputFolder{req["output"]=folder.path}
            if action=="colour" && reflecting {
                guard reflectionReady else {errorMessage="Select matching vinyl sides A and B or C and D from the same folder.";return}
                req["reflectionTreatment"]=reflectionMaterial
                req["reflectionTargets"]=rows.map{$0.url.path}
            } else if let ref=referenceURL{req["reference"]=ref.path}
            if action=="namesApply" {req["proposals"]=try JSONSerialization.jsonObject(with:JSONEncoder().encode(proposals))}
            for (key,value) in extra {req[key]=value}
            if action == "scan" {
                req["useColour"] = false
                req["slotReasons"] = slotNotes
                if usesLocalProcessPhotos {
                    req["discogs"] = ""
                    req["useNames"] = false
                    req["processCover"] = processCover?.path
                    req["processDisc"] = processDisc?.path
                }
            }
            activeScanRecipe=action=="scan" ? StudioScanRecipe(inputs:rows,discogs:req["discogs"] as? String ?? "",variant:req["variant"] as? String ?? "",useNames:req["useNames"] as? Bool ?? true,useColour:req["useColour"] as? Bool ?? false,labelExpandMM:enlargeLabel ? 1 : 0) : nil
            let request=cache.appendingPathComponent("request.json");try JSONSerialization.data(withJSONObject:req,options:.prettyPrinted).write(to:request)
            componentPhaseClocks=[:];componentDetails=[:];activePartCount=1;partTimers=[]
            busy=true;measuredProgress=nil;currentPart=nil;totalParts=nil;progressPhase="Preparing";phaseStartedAt=Date();lastProgressAt=Date();progressUnitsDone=nil;progressUnitsTotal=nil;completedParts=0;progressDetail="";cancelled=false;reportedError=false;receivedComplete=false;activeAction=action;activeLogFolder=cache;startedAt=Date();logText="";warnings=[];errorMessage=nil;stateText=action=="references" ? "Fetching Discogs photos…" : "Preparing…"
            if action=="colour" {activeColourSourcePaths=Set(rows.map{$0.url.path});activeColourOutputPaths=[]}
            else if ["scan","namesApply","manualCrop","cdDust","cdSpot"].contains(action) {outputs=[];showResults=false}
            let p=Process()
            p.arguments=[resources.appendingPathComponent("studio_bridge.py").path,request.path]
            var env=StudioDiscogsCredential.environment();env["SLEEVE_APP_VERSION"]=Bundle.main.object(forInfoDictionaryKey:"CFBundleShortVersionString") as? String;if lightCorrection{env["SLEEVE_LIGHT_COLUMNS"]=resources.appendingPathComponent("Tools/scanner-light-columns.json").path}else{env.removeValue(forKey:"SLEEVE_LIGHT_COLUMNS")};let tpl=nameTemplate.trimmingCharacters(in:.whitespaces);if tpl.isEmpty || tpl==StudioModel.defaultNameTemplate{env.removeValue(forKey:"SLEEVE_NAME_TEMPLATE")}else{env["SLEEVE_NAME_TEMPLATE"]=tpl};env["SLEEVE_CD_STACK_RING"]=removeStackRing ? "remove" : "keep"
            try SleeveImageRuntime.configure(p, environment:env)
            let token=UUID();currentToken=token
            let lineReader=PipeReader{[weak self] event in
                DispatchQueue.main.async {guard let self,self.currentToken==token else{return};self.receive(event)}
            }
            process=p
            try startBridgeProcess(p, reader:lineReader) { [weak self] status in
                DispatchQueue.main.async {guard let self,self.currentToken==token else{return};self.didFinish(status)}
            }
        } catch {
            busy=false;process=nil;finishEditing(success:false);lastEditingWasRetry=false;stateText="Not started";errorMessage="Processing couldn't be started: "+error.localizedDescription
        }
    }
    func receive(_ event:BridgeEvent) {
        switch event.event {
        case "audit":
            for var audit in event.audits ?? [] {
                if audit.centreOpen == false, let index=outputs.firstIndex(where:{$0.url.path==audit.path}), outputs[index].verdict == "GOOD" {
                    outputs[index].verdict="DOUBT"
                    outputs[index].why=(outputs[index].why ?? []) + ["No enclosed transparent CD centre detected."]
                }
                let item=outputs.first(where:{$0.url.path==audit.path})
                if let source=item?.previousVersion ?? item?.source,
                   let previous=reviews[source.path],previous.signature==fileFingerprint(source) {
                    audit.colourApplied = audit.colourApplied || (previous.audit?.colourApplied ?? false)
                    if activeAction != "scan" {audit.namesApplied = audit.namesApplied || (previous.audit?.namesApplied ?? false)}
                    audit.colourKnown = (audit.colourKnown == true) || (previous.audit?.colourKnown == true)
                }
                if var previous=reviews[audit.path],previous.signature==audit.signature,!previous.stale {
                    audit.colourApplied = audit.colourApplied || (previous.audit?.colourApplied ?? false)
                    if activeAction != "scan" {audit.namesApplied = audit.namesApplied || (previous.audit?.namesApplied ?? false)}
                    audit.colourKnown = (audit.colourKnown == true) || (previous.audit?.colourKnown == true)
                    previous.audit=audit;reviews[audit.path]=previous
                } else {reviews[audit.path]=ReviewRecord(signature:audit.signature,audit:audit)}
            }
        case "partStarted":
            if let id=event.partID,let part=event.part {
                partTimers.removeAll{$0.id==id}
                partTimers.append(PartTimer(id:id,part:part,started:Date()))
            }
        case "partFinished":
            if let id=event.partID {partTimers.removeAll{$0.id==id}}
        case "progress":
            let nextIndex=event.scope=="preparation" || event.scope=="finishing" ? nil : (event.index ?? currentPart)
            if let oldIndex=currentPart,let start=phaseStartedAt {componentPhaseClocks[oldIndex]=(progressPhase,start)}
            if event.phase != progressPhase || nextIndex != currentPart {
                if let index=nextIndex,let clock=componentPhaseClocks[index],clock.phase==event.phase {phaseStartedAt=clock.date}
                else {phaseStartedAt=Date()}
            }
            if nextIndex != currentPart {progressDetail=nextIndex.flatMap{componentDetails[$0]} ?? ""}
            activePartCount=max(0,event.activeParts ?? 1)
            lastProgressAt=Date();measuredProgress=event.fraction;currentPart=nextIndex;totalParts=event.total ?? totalParts;progressPhase=event.phase ?? ""
            progressUnitsDone=event.unitsDone;progressUnitsTotal=event.unitsTotal
            if let count=event.completedParts {completedParts=count}
            if let detail=event.detail,!detail.isEmpty {progressDetail=detail;if let index=nextIndex {componentDetails[index]=detail}}
            if event.scope=="preparation" || event.scope=="finishing" {progressDetail=""}
        case "status":stateText=event.message ?? "Working…"
        case "warning":warnings.append(event.message ?? "Check the log")
        case "log":
            logText += (event.message ?? "")+"\n"
            if logText.count>100_000{logText=String(logText.suffix(100_000))}
        case "destination":
            if let path=event.path {
                lastJobFolder=URL(fileURLWithPath:path)
                if activeAction=="scan" && editingSession==nil {saveScanDestination()}
            }
        case "references":
            references=(event.files ?? []).map{MediaItem(url:URL(fileURLWithPath:$0.path))};referenceURL=nil;referenceFromDiscogs=true
            stateText=event.message ?? "Choose a reference photo"
        case "names":proposals=event.rows ?? []
        case "outputs":
            for file in event.files ?? [] {
                let url=URL(fileURLWithPath:file.path)
                let previousURL=file.previousVersion.map{URL(fileURLWithPath:$0)}
                if let i=outputs.firstIndex(where:{$0.url==(previousURL ?? url)}),file.verdict != nil {
                    var item=outputs[i]
                    if let previousURL {
                        let notes=review(for:item).notes
                        item.url=url;item.previousVersion=previousURL
                        reviews[url.path]=ReviewRecord(signature:fileFingerprint(url),notes:notes)
                    } else {reviews[url.path]=nil}
                    let wasSelected=selectedID==item.id
                    item.id=UUID();item.verdict=file.verdict;item.why=file.why;item.choices=file.choices;item.message=file.message;item.applied=file.applied;item.seamDetails=file.seamDetails;item.upright=file.upright;item.assignmentEvidence=file.assignmentEvidence ?? item.assignmentEvidence
                    if let scans=file.scans {item.scans=scans}
                    item.occurrence = item.occurrence ?? file.occurrence
                    outputs[i]=item
                    if wasSelected {selectedID=item.id}
                } else if !outputs.contains(where:{$0.url==url}){
                    let source=file.source.flatMap{$0.isEmpty ? nil : URL(fileURLWithPath:$0)}
                    let part=file.part ?? inferredPart(url.lastPathComponent)
                    var item=MediaItem(url:url,part:part,source:source,partial:file.partial ?? false,occurrence:file.occurrence)
                    item.verdict=file.verdict;item.why=file.why;item.choices=file.choices;item.scans=file.scans;item.message=file.message;item.applied=file.applied;item.seamDetails=file.seamDetails;item.upright=file.upright;item.assignmentEvidence=file.assignmentEvidence ?? item.assignmentEvidence
                    item.dustSource=file.dustSource.map{URL(fileURLWithPath:$0)}
                    if activeAction=="colour" {mergeColourOutput(item)} else {outputs.append(item)}
                }
            }
        case "error":reportedError=true;stateText=cancelled ? "Stopped" : "Stopped on an error";if !cancelled{errorMessage=event.message}
        case "complete":receivedComplete=true;stateText=event.message ?? "Finished"
            // a part that could not be made is not in the final check: show it at once
            if let message=event.message,message.contains("NOT MADE") {errorMessage=message}
        default:break
        }
    }
    func didFinish(_ status:Int32) {
        busy=false;activePartCount=1;partTimers=[];process=nil
        if let folder=activeLogFolder{try? logText.write(to:folder.appendingPathComponent("app-log.txt"),atomically:true,encoding:.utf8)}
        if cancelled {stateText="Stopped by you"}
        else if status != 0 || !receivedComplete {
            if !reportedError{errorMessage="Processing didn't finish. See the log for the cause."}
            stateText="Stopped on an error";showLog=true
        }
        if status==0 && !warnings.isEmpty {stateText += " · \(warnings.count) notes in the log";showLog=true}
        if ["scan","namesApply","manualCrop","cdDust","cdSpot"].contains(activeAction) && !outputs.isEmpty {showResults=true;selectedID=outputs.first?.id;if status==0 && receivedComplete && !cancelled && activeQueueID==nil && panel != .queue{showReview=true}}
        if activeAction=="colour",!activeColourOutputPaths.isEmpty {
            showResults=true;selectedID=outputs.first(where:{activeColourOutputPaths.contains($0.url.path)})?.id;compare=0
        }
        if editingSession != nil && outputs.count != 1 && status==0 && receivedComplete && !cancelled {errorMessage="The new run didn't produce exactly one image. The previous results are kept."}
        let success=status==0 && receivedComplete && !cancelled && errorMessage==nil && (editingSession==nil || outputs.count==1)
        if !success && ["scan","colour","namesApply","manualCrop","cdDust","cdSpot"].contains(activeAction) {for i in outputs.indices where activeAction != "colour" || activeColourOutputPaths.contains(outputs[i].url.path) {outputs[i].partial=true}}
        activeProcessedPaths=outputs.filter{activeAction != "colour" || activeColourOutputPaths.contains($0.url.path)}.map{$0.url}
        let wasPartEdit=editingSession != nil
        let edited=finishEditing(success:success)
        if edited {showResults=true;if success{showReview=true}}
        recordFinishedRun(action:activeAction,success:success)
        saveExistingProject()
        if activeAction=="scan" && activeQueueID==nil && !wasPartEdit {
            if success {
                interruptedScan=nil;interruptedScanURL=nil;interruptedScanRevision=nil;persistLibrary()
            } else if canResumeScan {saveScanDestination()}
        }
        finishQueueItem(success:success,detail:stateText)
    }
}

final class ThumbnailStore: @unchecked Sendable {
    static let shared=ThumbnailStore()
    static let worker=DispatchQueue(label:"com.repriselabs.sleeve.preview",qos:.utility)
    private let cache=NSCache<NSString,NSImage>()
    init(){cache.totalCostLimit=120*1024*1024}
    func image(_ url:URL,maxPixel:Int)->NSImage? {
        let key=(url.path+"@"+String(maxPixel)+(fileFingerprint(url) ?? "")) as NSString
        if let image=cache.object(forKey:key){return image}
        guard let source=CGImageSourceCreateWithURL(url as CFURL,[kCGImageSourceShouldCache:false] as CFDictionary),let cg=CGImageSourceCreateThumbnailAtIndex(source,0,[kCGImageSourceCreateThumbnailFromImageAlways:true,kCGImageSourceThumbnailMaxPixelSize:maxPixel,kCGImageSourceCreateThumbnailWithTransform:true] as CFDictionary) else{return nil}
        let image=NSImage(cgImage:cg,size:NSSize(width:cg.width,height:cg.height));cache.setObject(image,forKey:key,cost:cg.width*cg.height*4);return image
    }
}
