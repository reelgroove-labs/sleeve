import Foundation
import AppKit
import Darwin

/// Sleeve's proposal for one slot: these scans together, with the side that was read if any.
struct SuggestedGroup: Decodable { var files:[String]; var part:String; var why:String? }

/// A slot in the arrange screen: one part (Front, Side A …) with its scans.
struct ScanSlot: Identifiable, Hashable, Codable {
    var id:String
    var part:String
    var items:[MediaItem]
}

/// Parts you can choose as a slot, in the order of a release.
let slotParts = ["front","back","inside","insert","inlay","sidea","sideb","sidec","sided","cd","cd1","cd2","sticker"] + cdParts + ["unknown"]

/// Folder memory is advisory. An unresolved slot must be offered for sorting
/// again, and a replacement file must not inherit "reference only" by name.
struct SavedScanLayout {
    private var slots:[String:(String,String)] = [:]
    private var references:Set<String> = []
    private var stamps:[String:String] = [:]
    private var savedAt:Int64?

    private static func nanoseconds(_ time:timespec)->Int64 {
        Int64(time.tv_sec) * 1_000_000_000 + Int64(time.tv_nsec)
    }

    private static func identity(_ url:URL)->(stamp:String,lastChange:Int64)? {
        var info=stat()
        guard lstat(url.path,&info)==0 else{return nil}
        let modified=nanoseconds(info.st_mtimespec), changed=nanoseconds(info.st_ctimespec)
        return ("\(info.st_ino):\(info.st_size):\(modified):\(changed)",max(modified,changed))
    }

    /// The bridge measured a complete window in one detail scan. Trust that
    /// finding only for the same detail and the complete, unchanged front.
    private static func confirmedWindow(_ fronts:[[String:Any]], folder:URL, importing:Set<String>)->Bool {
        let details=fronts.filter{$0["window_detail_stamps"] != nil}
        guard fronts.count==2, details.count==1,
              (details[0]["files"] as? [String])?.count==1,
              let proof=details[0]["window_detail_stamps"] as? [String:String] else{return false}
        let names=fronts.flatMap{$0["files"] as? [String] ?? []}
        guard names.count==proof.count,Set(names)==Set(proof.keys),importing.isSuperset(of:names) else{return false}
        return names.allSatisfy{name in
            guard let file=identity(folder.appendingPathComponent(name)) else{return false}
            return file.stamp==proof[name]
        }
    }

    init(folder:URL, importing:Set<String>) {
        guard let data=StudioLegacy.references(in:folder),
              let json=(try? JSONSerialization.jsonObject(with:data)) as? [String:Any] else{return}
        references=Set(json["reference_files"] as? [String] ?? [])
        stamps=json["reference_stamps"] as? [String:String] ?? [:]
        if !references.isSubset(of:stamps.keys) {
            // Old folders have only names. Keep those references if the
            // original scan hasn't changed since the arrangement was saved.
            var info=stat()
            for name in [".sleeve-references.json",StudioLegacy.referencesFile] {
                if lstat(folder.appendingPathComponent(name).path,&info)==0 {
                    savedAt=Self.nanoseconds(info.st_mtimespec)
                    break
                }
            }
        }
        let groups=json["scan_groups"] as? [[String:Any]] ?? []
        var candidates:[String:[Int]] = [:]
        for (index,group) in groups.enumerated() {
            guard let part=group["part"] as? String, part != "unknown", partChoices.contains(part),
                  let names=group["files"] as? [String],!importing.isDisjoint(with:names) else{continue}
            candidates[part,default:[]].append(index)
        }
        // Older versions could leave two saved fronts after a partial import.
        // Retry only conflicted slots. Repeated pages, stickers and a separate
        // window detail are legitimate and keep their original group numbers.
        for (part,indices) in candidates {
            if part=="front" && (indices.count>1 || groups[indices[0]]["window_detail_stamps"] != nil) {
                guard Self.confirmedWindow(indices.map{groups[$0]},folder:folder,importing:importing) else{continue}
            } else if indices.count>1 && part != "insert" && part != "sticker" {continue}
            for index in indices {
                for name in groups[index]["files"] as? [String] ?? [] where !references.contains(name) {
                    slots[name]=(part,"saved-\(index)")
                }
            }
        }
    }

    func item(_ url:URL, inferredPart:String)->MediaItem {
        let name=url.lastPathComponent
        var item=MediaItem(url:url,part:inferredPart)
        if let (part,id)=slots[name] {item.group=id;item.part=part}
        if references.contains(name),let file=Self.identity(url) {
            if let stamp=stamps[name] {
                item.reference=stamp==file.stamp
            } else if let savedAt {
                item.reference=file.lastChange<=savedAt
            }
        }
        return item
    }
}

extension StudioModel {
    /// Scans that are not in a slot (yet); references do not count.
    var unassignedInputs:[MediaItem] { inputs.filter{!$0.reference && ($0.group ?? "").isEmpty} }

    /// Only automatic proposals can be reconsidered. Manual slots remain untouched.
    var pendingAutomaticScans:[MediaItem] {
        inputs.filter{item in
            guard !item.reference else{return false}
            guard let id=item.group,!id.isEmpty else{return true}
            return item.part=="unknown" && slotNotes[id] != nil
        }
    }

    /// All slots: first those with scans (in the order of the first scan), then empty slots.
    var slots:[ScanSlot] {
        var order:[String]=[];var members:[String:[MediaItem]]=[:]
        for item in inputs where !item.reference {
            guard let group=item.group,!group.isEmpty else{continue}
            if members[group]==nil {order.append(group)}
            members[group,default:[]].append(item)
        }
        let filled=order.map{ScanSlot(id:$0,part:members[$0]?.first?.part ?? "unknown",items:members[$0] ?? [])}
        return filled+emptySlots.filter{slot in members[slot.id]==nil}
    }
    var arrangedCount:Int { inputs.filter{!$0.reference && !($0.group ?? "").isEmpty}.count }
    var arrangementSummary:String {
        let filled=slots.filter{!$0.items.isEmpty}
        let automatic=filled.filter{$0.part != "unknown" && slotNotes[$0.id] != nil}.reduce(0){$0+$1.items.count}
        let needsPart=filled.filter{$0.part=="unknown"}.reduce(0){$0+$1.items.count}
        let unassigned=unassignedInputs.count
        let assigned=arrangedCount-needsPart
        var details=["\(assigned) assigned, \(automatic) automatic"]
        if needsPart>0 {details.append("\(needsPart) need a part")}
        if unassigned>0 {details.append("\(unassigned) outside a slot")}
        return details.joined(separator:" · ")
    }

    @discardableResult func addSlot(part:String)->String {
        let id=UUID().uuidString
        emptySlots.append(ScanSlot(id:id,part:part,items:[]));return id
    }
    func slotPart(_ slot:String)->String {
        inputs.first(where:{$0.group==slot})?.part ?? emptySlots.first(where:{$0.id==slot})?.part ?? "unknown"
    }
    /// Puts a scan in a slot; it gets the part of that slot.
    func assign(_ id:UUID, to slot:String) {
        guard !busy,let i=inputs.firstIndex(where:{$0.id==id}) else{return}
        let part=slotPart(slot)
        if let from=inputs[i].group,from != slot {slotNotes[from]=nil}
        if inputs[i].group != slot {slotNotes[slot]=nil}
        inputs[i].group=slot;inputs[i].part=part;inputs[i].reference=false
        emptySlots.removeAll{$0.id==slot}
        proposals=[]
    }
    func unassign(_ id:UUID) {
        guard !busy,let i=inputs.firstIndex(where:{$0.id==id}) else{return}
        let slot=inputs[i].group;let part=inputs[i].part
        if let slot {slotNotes[slot]=nil}
        inputs[i].group=nil;inputs[i].part="unknown"
        // last scan out of a slot: the slot stays (empty)
        if let slot,!inputs.contains(where:{$0.group==slot}),!emptySlots.contains(where:{$0.id==slot}) {emptySlots.append(ScanSlot(id:slot,part:part,items:[]))}
        proposals=[]
    }
    func setSlotPart(_ slot:String,_ part:String) {
        guard !busy else{return}
        slotNotes[slot]=nil
        for i in inputs.indices where inputs[i].group==slot {inputs[i].part=part}
        if let e=emptySlots.firstIndex(where:{$0.id==slot}) {emptySlots[e].part=part}
        proposals=[]
    }
    func removeSlot(_ slot:String) {
        guard !busy else{return}
        for i in inputs.indices where inputs[i].group==slot {inputs[i].group=nil;inputs[i].part="unknown"}
        emptySlots.removeAll{$0.id==slot};slotNotes[slot]=nil
        proposals=[]
    }
    func clearArrangement() {
        guard !busy else{return}
        cancelSuggestion()
        for i in inputs.indices {inputs[i].group=nil;if !inputs[i].reference {inputs[i].part="unknown"}}
        emptySlots=[];proposals=[];slotNotes=[:];suggestStatus=""
    }
    /// All scans of a slot to another slot at once (for example one part that ended up in two stacks).
    func moveSlot(_ from:String, to:String) {
        guard !busy,from != to else{return}
        let part=slotPart(to)
        for i in inputs.indices where inputs[i].group==from {inputs[i].group=to;inputs[i].part=part}
        emptySlots.removeAll{$0.id==to||$0.id==from};slotNotes[from]=nil;slotNotes[to]=nil
        proposals=[]
    }
    /// Keep a scanner's running counter across filename changes. Move only
    /// the specified page scans, leaving manual assignments in place.
    func orderInsertSlots(_ groups:[String]) {
        guard groups.count>1 else{return}
        let wanted = Set(groups)
        let positions=inputs.indices.filter{inputs[$0].part=="insert" && wanted.contains(inputs[$0].group ?? "")}
        let pages=Dictionary(grouping:positions.map{inputs[$0]},by:{$0.group ?? ""})
        let ordered=groups.flatMap{pages[$0] ?? []}
        var reordered=inputs
        for (i,item) in zip(positions,ordered) {reordered[i]=item}
        if reordered != inputs {inputs=reordered}
    }

    /// Applies Sleeve's proposal to scans that are not in a slot yet (what you already
    /// arranged stays).
    func applySuggestion(_ groups:[SuggestedGroup]) {
        var pageSlots:[String]=[]
        var pending=Set(pendingAutomaticScans.map(\.id))
        let retrySlots=Set(inputs.filter{pending.contains($0.id)}.compactMap(\.group))
        for group in groups {
            let paths=Set(group.files.map{URL(fileURLWithPath:$0).resolvingSymlinksInPath().standardizedFileURL.path})
            let free=inputs.indices.filter{pending.contains(inputs[$0].id) && paths.contains(inputs[$0].url.resolvingSymlinksInPath().standardizedFileURL.path)}
            guard !free.isEmpty else{continue}
            for i in free {pending.remove(inputs[i].id)}
            if group.part == "reference" {
                for i in free {inputs[i].reference=true;inputs[i].group=nil}
                continue
            }
            let part=slotParts.contains(group.part) ? partForConfirmedPackaging(group.part) : "unknown"
            // fill an empty slot for this part (from the release); otherwise a new slot
            let slot=emptySlots.first(where:{$0.part==part})?.id ?? UUID().uuidString
            if part=="insert" && mediaFormat=="vinyl" {pageSlots.append(slot)}
            for i in free {inputs[i].group=slot;inputs[i].part=part}
            emptySlots.removeAll{$0.id==slot}
            if let why=group.why,!why.isEmpty {slotNotes[slot]=why}
            else {slotNotes[slot]=part=="unknown" ? "Choose a part or try automatic arrangement again." : "Grouped by Sleeve’s automatic arrangement."}
        }
        for id in retrySlots where !inputs.contains(where:{$0.group==id}) {slotNotes[id]=nil}
        orderInsertSlots(pageSlots)
        let scans=inputs.filter{!$0.reference}
        if !scans.isEmpty && scans.allSatisfy({!($0.group ?? "").isEmpty && $0.part != "unknown"}) {
            emptySlots=[]
        }
    }

    func suggestWhenFormatIsKnown() {
        guard mode == .scans,!restoringProject,!queueRunning,
              mediaFormat == "cd" || mediaFormat == "vinyl" else{return}
        suggestArrangement()
    }

    func chooseScanFormat(_ format:String) {
        guard mediaFormat != format else{return}
        cancelSuggestion()
        suggestStatus=""
        mediaFormat=format
        if packaging != "auto" && !packagingOptions(for:format).contains(where:{$0.0==packaging}) {packaging="auto"}
        suggestWhenFormatIsKnown()
    }

    func chooseScanPackaging(_ choice:String) {
        guard packaging != choice else{return}
        packaging=choice
        if mediaFormat=="cd" && choice=="maxi" {
            cancelSuggestion()
            for slot in slots where slot.part=="unknown" && slotNotes[slot.id] != nil {removeSlot(slot.id)}
            suggestWhenFormatIsKnown()
        } else if mediaFormat=="auto" {
            if ["jewel","slimjewel","superjewel","digipak","digisleeve","cardsleeve","maxi"].contains(choice) {
                chooseScanFormat("cd")
            } else if ["sleeve","gatefold"].contains(choice) {
                chooseScanFormat("vinyl")
            }
        }
    }

    func openArrangement() {
        panel = .arrange
        if suggestStatus.isEmpty {suggestWhenFormatIsKnown()}
    }

    var arrangementProgress:String {
        let scans=inputs.filter{!$0.reference}
        let named=scans.filter{!($0.group ?? "").isEmpty && $0.part != "unknown"}.count
        let remaining=scans.count-named
        return "\(named) of \(scans.count) scans assigned" + (remaining>0 ? " · \(remaining) to review" : "")
    }

    var arrangementStatusLabel:String {
        guard !suggestStatus.isEmpty,!suggesting else{return suggestStatus}
        return suggestStatus + " " + arrangementProgress + "."
    }

    func suggestArrangement() {
        guard !busy,!suggesting,!pendingAutomaticScans.isEmpty,let resources=Bundle.main.resourceURL else{return}
        let cache=FileManager.default.urls(for:.cachesDirectory,in:.userDomainMask)[0].appendingPathComponent("com.repriselabs.Sleeve/Arrange/"+UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at:cache,withIntermediateDirectories:true)
            // During a retry the other parts provide context, but only
            // pending scans can change slots when the answer comes back.
            let pending=pendingAutomaticScans
            let includeContext=(mediaFormat=="cd" && packaging=="maxi") || pending.contains{!($0.group ?? "").isEmpty}
            let candidates=includeContext ? inputs.filter{!$0.reference} : pending
            var request:[String:Any]=["action":"suggestGroups","inputs":candidates.map{["path":$0.url.path,"part":$0.part,"reference":false]},"discogs":discogs.trimmingCharacters(in:.whitespacesAndNewlines),"format":mediaFormat,"packaging":packaging,"slots":emptySlots.map{$0.part}]
            if usesLocalProcessPhotos {
                request["discogs"] = ""
                request["processCover"] = processCover?.path
            }
            let path=cache.appendingPathComponent("request.json");try JSONSerialization.data(withJSONObject:request).write(to:path)
            let process=Process()
            process.arguments=[resources.appendingPathComponent("studio_bridge.py").path,path.path]
            try SleeveImageRuntime.configure(process, environment:StudioDiscogsCredential.environment())
            let pipe=Pipe();process.standardOutput=pipe;process.standardError=pipe
            let reader=PipeReader{[weak self] event in DispatchQueue.main.async {
                guard let self,self.suggestProcess===process else{return}
                if let groups=event.groups {self.applySuggestion(groups)}
                switch event.event {
                case "complete":
                    if let message=event.message,
                       message.contains("took too long") || message.contains("kept as reference") ||
                       message.hasPrefix("No slots") || message.hasPrefix("No stacks") {
                        self.suggestStatus=message
                    } else {self.suggestStatus="Automatic arrangement finished."}
                case "error", "status":self.suggestStatus=event.message ?? self.suggestStatus
                default:break
                }
            }}
            suggesting=true;suggestStatus="Sorting the scans into stacks…";suggestProcess=process
            try process.run()
            DispatchQueue.global(qos:.utility).async {[weak self] in
                while true {let data=pipe.fileHandleForReading.availableData;if data.isEmpty{break};reader.accept(data)}
                reader.finish();process.waitUntilExit()
                DispatchQueue.main.async {
                    try? FileManager.default.removeItem(at:cache)
                    guard let self,self.suggestProcess===process else{return}
                    self.suggesting=false;self.suggestProcess=nil
                    if process.terminationStatus != 0 {self.suggestStatus="Automatic arrangement didn’t finish."}
                }
            }
        } catch {suggesting=false;suggestProcess=nil;suggestStatus="The suggestion couldn’t be started.";try? FileManager.default.removeItem(at:cache)}
    }
    func stopSuggestion() {suggestProcess?.terminate()}
    /// The scans are replaced by others: the suggestion for the old ones no longer counts.
    func cancelSuggestion() {
        let process=suggestProcess;suggestProcess=nil;suggesting=false
        if let process,process.isRunning {process.terminate()}
    }
}
