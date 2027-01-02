import Foundation
import AppKit
import Combine
import UniformTypeIdentifiers
import Darwin
import CryptoKit

enum StudioPanel: String, Identifiable {case queue, review, crop, cdSpots, retry, advice, arrange, release, help;var id:String{rawValue}}

let studioProjectType = UTType(exportedAs:"com.repriselabs.sleeve-project",conformingTo:.package)
let legacyStudioProjectType = UTType(importedAs:"nl.anoukmusic.scan-project",conformingTo:.package)
func fileFingerprint(_ url: URL) -> String? {
    var info = stat()
    guard url.resolvingSymlinksInPath().path.withCString({ lstat($0,&info) }) == 0 else {return nil}
    return "\(info.st_size):\(info.st_mtimespec.tv_sec):\(info.st_mtimespec.tv_nsec)"
}
struct ImageAudit: Codable {
    var path: String
    var signature: String?
    var readable: Bool
    var width: Int = 0
    var height: Int = 0
    var part: String = "front"
    var round: Bool?
    var centreOpen: Bool?
    var missingInteriorPercent: Double?
    var namesApplied: Bool = false
    var colourApplied: Bool = false
    var colourKnown: Bool?
    var message: String = ""
}
struct ReviewRecord: Codable {
    var signature: String?
    var audit: ImageAudit?
    var visualApproved = false
    var nameApproved = false
    var colourApproved = false
    var notes = ""
    var stale = false
    var completed: Bool {
        audit?.readable == true && !stale && audit?.round != false && audit?.centreOpen != false && (audit?.missingInteriorPercent ?? 0) < 0.2 && visualApproved && nameApproved && colourApproved
    }
}
struct WorkspaceSnapshot: Codable {
    var mode: WorkMode
    var inputs: [MediaItem]
    var outputs: [MediaItem]
    var selectedID: UUID?
    var showResults: Bool
    var discogs: String
    var useNames: Bool
    var useColour: Bool
    var variant: String
    var referenceFromDiscogs: Bool
    var references: [MediaItem]
    var referenceURL: URL?
    var processCover: URL? = nil
    var processDisc: URL? = nil
    var strength: Double
    var colourScope: String
    var colourBatch: Bool
    var proposals: [NameProposal]
    var outputFolder: URL?
    var lastJobFolder: URL?
    var reviews: [String:ReviewRecord]
    var warnings: [String]
    var logText: String
    var stateText: String
    var compare: Double
    var demo: Bool
    var colourSelection:Set<UUID>? = nil
    var reduceReflections:Bool? = nil
    var reflectionMaterial:String? = nil
    var enlargeLabel:Bool? = nil
    var lightCorrection:Bool? = nil   // transparent vinyl
    var colourLightness:Double? = nil
    var colourVividness:Double? = nil
    // Sleeve 0.5.69: the release belongs to the job or the project (a CD in the queue was processed as vinyl)
    var mediaFormat:String? = nil
    var releaseYear:String? = nil
    var packaging:String? = nil
    var releaseInfo:ReleaseInfo? = nil
    var releaseConfirmed:Bool? = nil
    var releaseStatus:String? = nil
    var emptySlots:[ScanSlot]? = nil
    var savedSlotNotes: [String:String]? = nil
    var removeStackRing:Bool? = nil
    var nameTemplate:String? = nil
    var reviewComplete: Bool { !outputs.isEmpty && outputs.allSatisfy { reviews[$0.url.path]?.completed == true && reviews[$0.url.path]?.signature == fileFingerprint($0.url) && !$0.partial } }
}
struct StudioRun: Codable, Identifiable {
    var id = UUID()
    var date = Date()
    var label: String
    var success: Bool
    var workspace: WorkspaceSnapshot
    var action: String? = nil
    var scanRecipe: StudioScanRecipe? = nil
    var processedPaths: [URL]? = nil
}
struct StudioProject: Codable {
    var schemaVersion = 1
    var id: UUID
    var title: String
    var modified = Date()
    var workspace: WorkspaceSnapshot
    var runs: [StudioRun]
}
enum QueueState: String, Codable {
    case waiting, running, done, failed, cancelled, interrupted
    var label: String {
        switch self {
        case .waiting:return "Ready to start"
        case .running:return "Processing"
        case .done:return "Processed"
        case .failed:return "Error · queue paused"
        case .cancelled:return "Stopped by you"
        case .interrupted:return "Interrupted · queue again"
        }
    }
}
struct StudioQueueItem: Codable, Identifiable {
    var id = UUID()
    var created = Date()
    var project: StudioProject
    var projectURL: URL?
    var projectRevision: String? = nil
    var state: QueueState = .waiting
    var detail = ""
}
struct StudioLibrary: Codable {
    var schemaVersion = 1
    var queue: [StudioQueueItem] = []
    var recentProjects: [URL] = []
    var interruptedScan: StudioProject? = nil
    var interruptedScanURL: URL? = nil
    var interruptedScanRevision: String? = nil
}

func scanCheckpointExists(_ folder: URL?) -> Bool {
    guard let folder else { return false }
    let checkpoint = folder.appendingPathComponent(".sleeve-resume", isDirectory:true)
    guard let parts = try? FileManager.default.contentsOfDirectory(at:checkpoint,includingPropertiesForKeys:nil) else {return false}
    return parts.contains { Int($0.lastPathComponent) != nil
        && FileManager.default.fileExists(atPath:$0.appendingPathComponent("result.json").path) }
}
enum ProjectFiles {
    private static func digest(_ data:Data) -> String {
        Data(SHA256.hash(data:data)).base64EncodedString()
    }
    static func matches(_ folder: URL, id:UUID, revision:String?) -> Bool {
        guard let revision, let data=try? Data(contentsOf:folder.appendingPathComponent("Project.json")),
              digest(data)==revision, let stored=try? JSONDecoder().decode(Identity.self,from:data) else{return false}
        return stored.id==id
    }
    private struct Identity:Decodable {let id:UUID}
    private struct ProjectChanged:LocalizedError {
        var errorDescription:String? {"The project on disk has changed or is no longer available. Save As to keep your work separately."}
    }
    @discardableResult
    static func write(_ document: StudioProject, to folder: URL, replacing revision:String? = nil) throws -> String {
        guard ["sleeveproject","anoukproject"].contains(folder.pathExtension.lowercased()) else {throw CocoaError(.fileWriteInvalidFileName)}
        if revision != nil && !matches(folder,id:document.id,revision:revision) {throw ProjectChanged()}
        try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
        var stored=document
        stored.workspace=try retainReferences(stored.workspace,at:folder,portable:true)
        for i in stored.runs.indices {stored.runs[i].workspace=try retainReferences(stored.runs[i].workspace,at:folder,portable:true)}
        let destination=folder.appendingPathComponent("Project.json")
        if let revision {
            // Retaining source photos can take time. Recheck before writing and avoid
            // invalidating queued work merely because a no-op autosave changed the date.
            guard let data=try? Data(contentsOf:destination),digest(data)==revision else{throw ProjectChanged()}
            if let old=try? JSONDecoder().decode(StudioProject.self,from:data) {
                var unchanged=stored
                unchanged.modified=old.modified
                if try JSONEncoder.studio.encode(unchanged)==data {return revision}
            }
        }
        let data=try JSONEncoder.studio.encode(stored)
        try data.write(to:destination,options:.atomic)
        return digest(data)
    }
    static func read(_ folder: URL) throws -> StudioProject {
        try readWithRevision(folder).document
    }
    static func readWithRevision(_ folder:URL) throws -> (document:StudioProject,revision:String) {
        let data=try Data(contentsOf:folder.appendingPathComponent("Project.json"))
        var document=try JSONDecoder().decode(StudioProject.self,from:StudioLegacy.upgrade(data))
        guard document.schemaVersion==1 else {throw CocoaError(.fileReadCorruptFile)}
        document.workspace=try resolveReferences(document.workspace,at:folder)
        for i in document.runs.indices {document.runs[i].workspace=try resolveReferences(document.runs[i].workspace,at:folder)}
        return (document,digest(data))
    }
    static func retainReferences(_ workspace: WorkspaceSnapshot,at folder:URL,portable:Bool) throws -> WorkspaceSnapshot {
        var copy=workspace
        let assets=folder.appendingPathComponent("Assets");try FileManager.default.createDirectory(at:assets,withIntermediateDirectories:true)
        func retained(_ url:URL) throws -> URL {
            guard FileManager.default.fileExists(atPath:url.path) else {return url}
            if url.deletingLastPathComponent().standardizedFileURL == assets.standardizedFileURL {
                return portable ? URL(string:"studio-asset:///"+url.lastPathComponent)! : url
            }
            let signature=fileFingerprint(url) ?? ""
            let digest=SHA256.hash(data:Data((url.path+signature).utf8)).prefix(12).map{String(format:"%02x",$0)}.joined()
            let name=digest+"."+url.pathExtension.lowercased()
            let target=assets.appendingPathComponent(name)
            if !FileManager.default.fileExists(atPath:target.path) {try FileManager.default.copyItem(at:url,to:target)}
            return portable ? URL(string:"studio-asset:///"+name)! : target
        }
        copy.referenceURL=try copy.referenceURL.map{try retained($0)}
        copy.processCover=try copy.processCover.map(retained)
        copy.processDisc=try copy.processDisc.map(retained)
        for i in copy.references.indices {copy.references[i].url=try retained(copy.references[i].url)}
        return copy
    }
    static func resolveReferences(_ workspace: WorkspaceSnapshot,at folder:URL) throws -> WorkspaceSnapshot {
        var copy=workspace
        func resolved(_ url:URL) throws -> URL {
            guard url.scheme=="studio-asset" else{return url}
            let name=url.lastPathComponent
            guard !name.isEmpty,name != ".",name != "..",url.path=="/"+name else{throw CocoaError(.fileReadCorruptFile)}
            return folder.appendingPathComponent("Assets").appendingPathComponent(name)
        }
        copy.referenceURL=try copy.referenceURL.map{try resolved($0)}
        copy.processCover=try copy.processCover.map(resolved)
        copy.processDisc=try copy.processDisc.map(resolved)
        for i in copy.references.indices {copy.references[i].url=try resolved(copy.references[i].url)}
        return copy
    }
}
extension JSONEncoder {
    static var studio: JSONEncoder {let encoder=JSONEncoder();encoder.outputFormatting=[.prettyPrinted,.sortedKeys];return encoder}
}

@MainActor extension StudioModel {
    var titleForEdition: String {
        let value=editionTitle.trimmingCharacters(in:.whitespacesAndNewlines)
        return value.isEmpty ? (inputs.first?.url.deletingLastPathComponent().lastPathComponent ?? "New Release") : value
    }
    var pendingCount: Int {queue.filter{$0.state == .waiting}.count}
    var reviewCount: Int {outputs.filter{review(for:$0).completed}.count}
    var selectedResult: MediaItem? {showResults ? selected : nil}
    func review(for item:MediaItem) -> ReviewRecord {
        let fingerprint=fileFingerprint(item.url)
        var value=reviews[item.url.path] ?? ReviewRecord(signature:fingerprint)
        if value.signature != fingerprint {
            let notes=value.notes;value=ReviewRecord(signature:fingerprint,notes:notes,stale:true)
        }
        return value
    }
    func updateReview(_ item:MediaItem,_ change:(inout ReviewRecord)->Void) {
        guard !busy else{return}
        var value=review(for:item);change(&value);reviews[item.url.path]=value
        for i in runs.indices {if runs[i].workspace.outputs.contains(where:{$0.url.path==item.url.path}) {runs[i].workspace.reviews[item.url.path]=value}}
        for i in queue.indices {if queue[i].project.workspace.outputs.contains(where:{$0.url.path==item.url.path}) {queue[i].project.workspace.reviews[item.url.path]=value}}
        persistLibrary();scheduleProjectSave()
    }
    func captureWorkspace() -> WorkspaceSnapshot {
        if busy,let session=editingSession{return session.workspace}
        var checked=reviews
        for item in outputs {checked[item.url.path]=review(for:item)}
        return WorkspaceSnapshot(mode:mode,inputs:inputs,outputs:outputs,selectedID:selectedID,showResults:showResults,discogs:discogs,useNames:useNames,useColour:useColour,variant:variant,referenceFromDiscogs:referenceFromDiscogs,references:references,referenceURL:referenceURL,processCover:processCover,processDisc:processDisc,strength:strength,colourScope:colourScope,colourBatch:colourBatch,proposals:proposals,outputFolder:outputFolder,lastJobFolder:lastJobFolder,reviews:checked,warnings:warnings,logText:logText,stateText:stateText,compare:compare,demo:demo,colourSelection:colourSelection,reduceReflections:reduceReflections,reflectionMaterial:reflectionMaterial,enlargeLabel:enlargeLabel,lightCorrection:lightCorrection,colourLightness:colourLightness,colourVividness:colourVividness,mediaFormat:mediaFormat,releaseYear:releaseYear,packaging:packaging,releaseInfo:releaseInfo,releaseConfirmed:releaseConfirmed,releaseStatus:releaseStatus,emptySlots:emptySlots,savedSlotNotes:slotNotes,removeStackRing:removeStackRing,nameTemplate:nameTemplate)
    }
    func captureProject() -> StudioProject {StudioProject(id:projectID,title:titleForEdition,workspace:scanReviewAfterColour ?? captureWorkspace(),runs:runs)}
    func restoreProcessingPreferences(_ snapshot: WorkspaceSnapshot? = nil) {
        removeStackRing=snapshot?.removeStackRing ?? UserDefaults.standard.bool(forKey:"removeStackRing")
        nameTemplate=snapshot?.nameTemplate ?? UserDefaults.standard.string(forKey:"nameTemplate") ?? Self.defaultNameTemplate
    }
    func restoreWorkspace(_ snapshot: WorkspaceSnapshot) {
        cancelReleaseAdvice(clear:true);cancelReleaseLoading()
        restoringProject=true;defer{restoringProject=false}
        restoreProcessingPreferences(snapshot)
        let sameRelease = !snapshot.discogs.isEmpty && snapshot.discogs==discogs
        let sameScans = inputs.map{$0.id}==snapshot.inputs.map{$0.id}
        mode=snapshot.mode;inputs=snapshot.inputs;outputs=snapshot.outputs.map{repairLegacyResultPart($0)};selectedID=snapshot.selectedID;showResults=snapshot.showResults
        discogs=snapshot.discogs;useNames=snapshot.useNames;useColour=snapshot.useColour;variant=snapshot.variant
        referenceFromDiscogs=snapshot.referenceFromDiscogs;references=snapshot.references;referenceURL=snapshot.referenceURL;processCover=snapshot.processCover;processDisc=snapshot.processDisc;strength=snapshot.strength
        reduceReflections=snapshot.reduceReflections ?? false;reflectionMaterial=snapshot.reflectionMaterial ?? "black";colourScope=snapshot.colourScope;colourBatch=snapshot.colourBatch;colourSelection=snapshot.colourSelection ?? Set((colourScope=="vinyl" ? colourCandidates : Array(colourCandidates.prefix(1))).map{$0.id});proposals=snapshot.proposals;outputFolder=snapshot.outputFolder;lastJobFolder=snapshot.lastJobFolder
        enlargeLabel=snapshot.enlargeLabel ?? false
        lightCorrection=snapshot.lightCorrection ?? false
        if !sameScans {cancelSuggestion();suggestStatus="";slotNotes=[:]}
        emptySlots=snapshot.emptySlots ?? (sameScans ? emptySlots : [])
        if let format=snapshot.mediaFormat {
            mediaFormat=format;releaseYear=snapshot.releaseYear ?? "";packaging=snapshot.packaging ?? "auto"
            releaseInfo=snapshot.releaseInfo;releaseConfirmed=snapshot.releaseConfirmed ?? false;releaseStatus=snapshot.releaseStatus ?? ""
        } else if !sameRelease {
            // saved before 0.5.69, without a release: never take over that of the previous work, but do use what was remembered for these scans
            mediaFormat="auto";releaseYear="";packaging="auto";releaseInfo=nil;releaseConfirmed=false;releaseStatus=""
            if let saved=rememberedRelease(),saved.discogs==discogs {
                releaseYear=saved.year;packaging=saved.packaging;mediaFormat=saved.format;releaseInfo=saved.info;releaseConfirmed=true
            }
        }
        colourLightness=snapshot.colourLightness ?? 0;colourVividness=snapshot.colourVividness ?? 1
        slotNotes=snapshot.savedSlotNotes ?? [:]
        reviews=snapshot.reviews;warnings=snapshot.warnings;logText=snapshot.logText;stateText=snapshot.stateText;compare=snapshot.compare;demo=snapshot.demo
        cancelled=false;errorMessage=nil;startedAt=nil;measuredProgress=nil;currentPart=nil;totalParts=nil;progressPhase=""
        for item in outputs {reviews[item.url.path]=review(for:item)}
    }
    func initializeLibrary() {
        guard let file=libraryURL else{return}
        if FileManager.default.fileExists(atPath:file.path) {
            do {
                let library=try JSONDecoder().decode(StudioLibrary.self,from:StudioLegacy.upgrade(Data(contentsOf:file)))
                guard library.schemaVersion==1 else{throw CocoaError(.fileReadCorruptFile)}
                queue=library.queue;recentProjects=library.recentProjects
                if let interrupted=library.interruptedScan,scanCheckpointExists(interrupted.workspace.lastJobFolder) {
                    interruptedScan=interrupted;interruptedScanURL=library.interruptedScanURL
                    restoreWorkspace(interrupted.workspace)
                    projectID=interrupted.id;editionTitle=interrupted.title;runs=interrupted.runs
                    if let url=interruptedScanURL,ProjectFiles.matches(url,id:interrupted.id,revision:library.interruptedScanRevision) {
                        projectURL=url;projectRevision=library.interruptedScanRevision;interruptedScanRevision=projectRevision
                    } else {interruptedScanURL=nil}
                    stateText="Scan interrupted · saved parts are ready to resume"
                }
                for i in queue.indices where queue[i].state == .running {queue[i].state = .interrupted;queue[i].detail="The previous session ended during this task. Nothing is repeated automatically."}
                persistLibrary()
            } catch {errorMessage="The saved queue couldn't be read. The file is kept; your scans and results are unchanged.";libraryWritable=false}
        }
        projectObservation=objectWillChange.sink{[weak self] _ in self?.scheduleProjectSave()}
    }
    private var canAutosaveProject: Bool {
        projectURL != nil && !restoringProject && !savingProject && !busy && projectSaveText != "Saving failed"
    }
    func scheduleProjectSave() {
        guard canAutosaveProject else{return}
        projectSaveWork?.cancel()
        let task=DispatchWorkItem{[weak self] in Task{@MainActor in
            guard let self,self.canAutosaveProject else{return}
            self.saveExistingProject()
        }}
        projectSaveWork=task;DispatchQueue.main.asyncAfter(deadline:.now()+0.7,execute:task)
    }
    @discardableResult
    func saveExistingProject() -> Bool {
        if let url=projectURL {return writeProject(to:url,replacing:projectRevision)}
        if let unsavedProjectError {
            errorMessage=unsavedProjectError
            return false
        }
        return true
    }
    private func writeProject(to url: URL,replacing revision:String? = nil) -> Bool {
        guard !savingProject,!restoringProject else{return false}
        savingProject=true;defer{savingProject=false}
        projectSaveWork?.cancel();projectSaveWork=nil
        let failurePrefix="The project couldn't be saved: "
        do {
            projectRevision=try ProjectFiles.write(captureProject(),to:url,replacing:revision)
            projectSaveText="Project saved"
            unsavedProjectError=nil
            if errorMessage?.hasPrefix(failurePrefix)==true {errorMessage=nil}
            return true
        } catch {
            queueRunning=false
            projectSaveText="Saving failed"
            let message=failurePrefix+error.localizedDescription
            errorMessage=message
            if projectURL==nil {unsavedProjectError=message}
            return false
        }
    }
    func saveProjectAs() {
        guard !busy else{return}
        let panel=NSSavePanel();panel.title="Save your release as a project";panel.allowedContentTypes=[studioProjectType];panel.canCreateDirectories=true
        panel.nameFieldStringValue=titleForEdition+".sleeveproject"
        guard panel.runModal() == .OK,let url=panel.url else{return}
        saveProjectAs(to:url)
    }
    func saveProjectAs(to url: URL) {
        guard !busy,writeProject(to:url) else{return}
        projectURL=url;rememberProject(url)
    }
    func pickProject() {
        guard !busy else{return}
        let panel=NSOpenPanel();panel.title="Open a Sleeve project";panel.allowedContentTypes=[studioProjectType,legacyStudioProjectType];panel.canChooseDirectories=false;panel.canChooseFiles=true
        if panel.runModal() == .OK,let url=panel.url {openProject(url)}
    }
    func openProject(_ url:URL) {
        guard !busy else{errorMessage="Let the active task finish first or stop processing.";return}
        guard saveExistingProject() else{return}
        do {
            let (document,revision)=try ProjectFiles.readWithRevision(url)
            reviewBeforeColour=nil;restoreWorkspace(document.workspace);restoringProject=true
            projectID=document.id;editionTitle=document.title;runs=document.runs;projectURL=url;projectRevision=revision;projectSaveText="Project opened";restoringProject=false
            rememberProject(url);panel=nil   // a window that was open belongs to the previous work
            let missing=inputs.filter{!FileManager.default.fileExists(atPath:$0.url.path)}.count
            if missing>0 {errorMessage="\(missing) source files are no longer where they were saved. Results and settings are kept; add the sources again if you want to process them."}
        } catch {errorMessage="This project couldn't be opened: "+error.localizedDescription}
    }
    func rememberProject(_ url:URL) {recentProjects.removeAll{$0.path==url.path};recentProjects.insert(url,at:0);recentProjects=Array(recentProjects.prefix(10));persistLibrary()}
    @discardableResult func persistLibrary() -> Bool {
        guard libraryWritable,let url=libraryURL else{return false}
        do {
            try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),withIntermediateDirectories:true)
            try JSONEncoder.studio.encode(StudioLibrary(queue:queue,recentProjects:recentProjects,interruptedScan:interruptedScan,interruptedScanURL:interruptedScanURL,interruptedScanRevision:interruptedScanRevision)).write(to:url,options:.atomic)
            return true
        } catch {queueRunning=false;errorMessage="The queue couldn't be saved. Automatic continuation is paused: "+error.localizedDescription;return false}
    }
    func enqueueCurrent() {
        guard libraryWritable,canStart,let libraryURL else{errorMessage="First choose source images, the required settings and an output folder.";return}
        guard saveExistingProject() else{return}
        do {
            var project=captureProject()
            project.workspace=try ProjectFiles.retainReferences(project.workspace,at:libraryURL.deletingLastPathComponent().appendingPathComponent("QueueReferences"),portable:false)
            queue.append(StudioQueueItem(project:project,projectURL:projectURL,projectRevision:projectRevision));guard persistLibrary() else {queue.removeLast();return};showQueue=true
        } catch {errorMessage="The reference photo couldn't be saved with the queue: "+error.localizedDescription}
    }
    func startQueue() {
        guard libraryWritable,!busy,pendingCount>0 else{return}
        guard saveExistingProject() else{return}
        queueRunning=true;showQueue=true;runNextQueuedItem()
    }
    func pauseQueue() {queueRunning=false;persistLibrary()}
    private func restoreQueuedItem(_ item:StudioQueueItem) {
        // Settings in the queue are frozen. An older copy must never replace a
        // newer edit, another release at the same path or a missing project.
        projectURL=nil;projectRevision=nil
        reviewBeforeColour=nil;restoreWorkspace(item.project.workspace)
        projectID=item.project.id;editionTitle=item.project.title;runs=item.project.runs
        if let url=item.projectURL,ProjectFiles.matches(url,id:projectID,revision:item.projectRevision) {
            projectURL=url;projectRevision=item.projectRevision;projectSaveText="Project opened"
        } else {
            projectSaveText=item.projectURL == nil ? "Not saved yet" : "Queue copy · Save As to keep separately"
        }
    }
    func runNextQueuedItem() {
        guard queueRunning,!busy,activeQueueID==nil else{return}
        guard let i=queue.firstIndex(where:{$0.state == .waiting}) else{queueRunning=false;return}
        let item=queue[i]
        restoreQueuedItem(item)
        activeQueueID=item.id;queue[i].state = .running;queue[i].detail=""
        guard persistLibrary() else {queue[i].state = .waiting;activeQueueID=nil;return}
        launch(action:mode == .scans ? "scan" : mode == .colour ? "colour" : "namesApply",extra:resumeScanRequest())
        if !busy && activeQueueID==item.id {finishQueueItem(success:false,detail:errorMessage ?? "The task couldn't be started.")}
    }
    func mergeSavedRuns() {
        if let url=projectURL,let previous=try? ProjectFiles.read(url),previous.id==projectID {
            let ids=Set(runs.map{$0.id});runs += previous.runs.filter{!ids.contains($0.id)}
            runs.sort{$0.date<$1.date}
        }
    }
    func finishQueueItem(success:Bool,detail:String) {
        guard let id=activeQueueID,let i=queue.firstIndex(where:{$0.id==id}) else{return}
        queue[i].projectRevision=projectURL == queue[i].projectURL ? projectRevision : nil
        queue[i].state=cancelled ? .cancelled : success ? .done : .failed;queue[i].detail=detail;queue[i].project=captureProject();activeQueueID=nil
        if !success || cancelled {queueRunning=false}
        persistLibrary()
        if queueRunning {Task{@MainActor [weak self] in self?.runNextQueuedItem()}}
    }
    func retryQueuedItem(_ id:UUID) {
        guard !busy,let i=queue.firstIndex(where:{$0.id==id}),queue[i].state != .running else{return}
        queue[i].state = .waiting;queue[i].detail="";persistLibrary()
    }
    func removeQueuedItem(_ id:UUID) {guard !busy else{return};queue.removeAll{$0.id==id};persistLibrary()}
    func moveQueuedItem(_ id:UUID,by offset:Int) {
        guard !busy,let i=queue.firstIndex(where:{$0.id==id}) else{return}
        let target=i+offset;guard queue.indices.contains(target) else{return};queue.swapAt(i,target);persistLibrary()
    }
    func viewQueuedItem(_ id:UUID) {
        guard !busy,let item=queue.first(where:{$0.id==id}) else{return}
        guard saveExistingProject() else{return}
        queueRunning=false;restoreQueuedItem(item);panel=item.project.workspace.outputs.isEmpty ? nil : .review
    }
    func showRun(_ id:UUID) {
        guard !busy,let run=runs.first(where:{$0.id==id}) else{return}
        guard saveExistingProject() else{return}
        reviewBeforeColour=nil;restoreWorkspace(run.workspace);showReview=true
    }
    func recordFinishedRun(action:String,success:Bool) {
        guard ["scan","colour","namesApply","manualCrop"].contains(action) else{return}
        mergeSavedRuns();runs.append(StudioRun(label:action=="manualCrop" ? "Round crop adjusted" : lastEditingWasRetry ? "One part reprocessed" : mode.title,success:success,workspace:captureWorkspace(),action:action,scanRecipe:action=="scan" ? activeScanRecipe : nil,processedPaths:activeProcessedPaths));lastEditingWasRetry=false
        saveExistingProject()
    }
    func resumeScanRequest() -> [String:Any] {
        guard canResumeScan,let folder=lastJobFolder else{return [:]}
        return ["resumeFrom":folder.path]
    }
    func saveScanDestination() {
        if let id=activeQueueID,let index=queue.firstIndex(where:{$0.id==id}) {
            queue[index].project.workspace.lastJobFolder=lastJobFolder
        } else {
            interruptedScan=captureProject()
            interruptedScanURL=projectURL
            interruptedScanRevision=projectRevision
        }
        persistLibrary()
    }
    func prepareForQuit() {
        cancelReleaseAdvice()
        queueRunning=false
        if let id=activeQueueID,let i=queue.firstIndex(where:{$0.id==id}) {queue[i].state = .interrupted;queue[i].detail="The app was closed during the task.";queue[i].project=captureProject()}
        persistLibrary();cancel()
    }
    func exportReview() {
        guard let folder=lastJobFolder ?? outputFolder else{return}
        let stem="Final-check-"+UUID().uuidString.prefix(8)
        do {
            let document=captureProject()
            try JSONEncoder.studio.encode(document).write(to:folder.appendingPathComponent(String(stem)+".json"),options:.atomic)
            var lines=[titleForEdition,"FINAL CHECK", "Approved by you: \(reviewCount) of \(outputs.count)", ""]
            for item in outputs {
                let r=review(for:item)
                lines += [item.title,"File readable: \(r.audit?.readable == true ? "yes" : "not confirmed")","Round measured: \(r.audit?.round.map{$0 ? "yes" : "no"} ?? "not measurable / not applicable")","Image / name / color approved by you: \(r.visualApproved) / \(r.nameApproved) / \(r.colourApproved)",r.audit?.message ?? "",r.notes,""]
            }
            try lines.joined(separator:"\n").write(to:folder.appendingPathComponent(String(stem)+".txt"),atomically:true,encoding:.utf8)
            stateText="Check report saved with the results"
        } catch {errorMessage="The check report couldn't be saved: "+error.localizedDescription}
    }
    func auditCurrentResults() {guard !outputs.isEmpty,!busy else{return};launch(action:"audit")}
}
