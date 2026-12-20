import Foundation
import AppKit

/// Release data from Discogs (scan_release.py) for the confirmation window.
struct ReleaseInfo: Codable, Equatable {
    var id:Int; var url:String; var artist:String; var title:String; var year:String
    var country:String; var label:String; var catno:String; var format:String; var formatText:String
    var qty:Int; var colour:String; var packaging:String; var packagingLabel:String
    var packagingFromDiscogs:Bool; var sides:[String]; var slots:[String]; var thumbs:[String]?
    var transparent:String?; var transparentWhy:String?   // 'yes' / 'no' / 'unknown' from Discogs (scan_release.transparency)
}

let packagingChoices:[(String,String)] = [("jewel","Jewel case"),("slimjewel","CD single – slim jewel case"),("superjewel","Super Jewel Box"),
                                          ("digipak","Digipak"),("digisleeve","Digisleeve"),("cardsleeve","CD single – cardboard sleeve"),("maxi","Maxi single – folded cover and insert"),("sleeve","Sleeve (vinyl)"),("gatefold","Gatefold sleeve (vinyl)"),("unknown","Other / unknown")]

func packagingOptions(for format:String)->[(String,String)] {
    packagingChoices.filter { option in
        if format=="auto" || option.0=="unknown" {return true}
        let vinyl=["sleeve","gatefold"].contains(option.0)
        return format=="vinyl" ? vinyl : !vinyl
    }
}

extension StudioModel {
    private var releaseMemoryURL:URL? { inputs.first.map{$0.url.deletingLastPathComponent().appendingPathComponent(".sleeve-release.json")} }

    /// After dragging in: take over a release confirmed before for this folder, otherwise show the window.
    func offerReleaseConfirmation() {
        guard !inputs.isEmpty,!restoringProject,!queueRunning else{return}
        if releaseConfirmed {suggestWhenFormatIsKnown();return}
        if let saved=rememberedRelease() {
            discogs=saved.discogs;releaseYear=saved.year;packaging=saved.packaging;mediaFormat=saved.format;releaseInfo=saved.info;releaseConfirmed=true
            lightCorrection=saved.transparent ?? (saved.info?.transparent=="yes")
            releaseStatus="Release remembered for these scans: \(saved.info?.title ?? saved.discogs)"
            if emptySlots.isEmpty && arrangedCount==0, let parts=saved.info?.slots {for part in parts {addSlot(part:part)}}
            suggestWhenFormatIsKnown()
            return
        }
        DispatchQueue.main.async {[weak self] in
            guard let self,self.panel==nil,!self.busy else{return}
            self.panel = .release
            if !self.discogs.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && self.releaseInfo==nil {self.loadReleaseInfo()}
        }
    }

    /// Another link is another release: the confirmed details (year, packaging, format) of the old one no longer count.
    func linkChanged(from old:String) {
        cancelReleaseAdvice();proposals=[];references=[];if referenceFromDiscogs {referenceURL=nil}
        func key(_ link:String)->String {link.range(of:#"/(release|master)/\d+"#,options:.regularExpression).map{String(link[$0])} ?? link.trimmingCharacters(in:.whitespacesAndNewlines)}
        if key(old) != key(discogs) {
            cancelSuggestion()
            suggestStatus=""
            forgetRelease()
        }
    }
    /// What you chose yourself without a Discogs release (format, packaging) stays.
    func forgetRelease() {
        cancelReleaseLoading()
        if releaseInfo != nil || !releaseYear.isEmpty {releaseInfo=nil;releaseYear="";packaging="auto";mediaFormat="auto";lightCorrection=false}
        releaseConfirmed=false;releaseStatus=""
    }
    func cancelReleaseLoading() {
        let process=releaseProcess;releaseProcess=nil;releaseLoading=false
        if let process,process.isRunning {process.terminate()}
    }

    func applyReleaseInfo(_ info:ReleaseInfo) {
        releaseConfirmed=false;releaseInfo=info;releaseYear=info.year
        // The user can choose the packaging while Discogs is loading.
        if packaging=="auto" {packaging=info.packaging}
        lightCorrection=info.transparent=="yes"   // transparent according to Discogs: light correction on; in doubt off until you choose
        releaseStatus=info.packagingFromDiscogs ? "Found on Discogs. Check the details." : "Discogs doesn't say how this release is packed. Choose the packaging."
    }

    /// Fetches the release data (bridge: action releaseInfo).
    func loadReleaseInfo() {
        let link=discogs.trimmingCharacters(in:.whitespacesAndNewlines)
        guard !link.isEmpty,let resources=Bundle.main.resourceURL else{releaseStatus="Paste a Discogs link or choose a release first.";return}
        let cache=FileManager.default.urls(for:.cachesDirectory,in:.userDomainMask)[0].appendingPathComponent("com.repriselabs.Sleeve/Release/"+UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at:cache,withIntermediateDirectories:true)
            let request:[String:Any]=["action":"releaseInfo","discogs":link,"inputs":[]]
            let path=cache.appendingPathComponent("request.json");try JSONSerialization.data(withJSONObject:request).write(to:path)
            let process=Process()
            let runtime=FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0].appendingPathComponent("com.repriselabs.Sleeve/Runtime/bin/python3")
            process.executableURL=FileManager.default.isExecutableFile(atPath:runtime.path) ? runtime : URL(fileURLWithPath:"/usr/bin/python3")
            process.arguments=[resources.appendingPathComponent("studio_bridge.py").path,path.path]
            var env=StudioDiscogsCredential.environment();env["PYTHONUNBUFFERED"]="1";env["PYTHONDONTWRITEBYTECODE"]="1";process.environment=env
            let pipe=Pipe();process.standardOutput=pipe;process.standardError=pipe
            let reader=PipeReader{[weak self] event in DispatchQueue.main.async {
                guard let self,self.releaseProcess===process else{return}
                if let info=event.info {self.applyReleaseInfo(info)}
                if event.event=="error" {self.releaseStatus=event.message ?? "The release couldn't be loaded."}
            }}
            cancelReleaseLoading();releaseProcess=process;releaseLoading=true;releaseStatus="Fetching the release from Discogs…"
            try process.run()
            DispatchQueue.global(qos:.utility).async {[weak self] in
                while true {let data=pipe.fileHandleForReading.availableData;if data.isEmpty{break};reader.accept(data)}
                reader.finish();process.waitUntilExit()
                DispatchQueue.main.async {if let self,self.releaseProcess===process {self.releaseLoading=false;self.releaseProcess=nil}}
            }
        } catch {releaseLoading=false;releaseProcess=nil;releaseStatus="The release couldn't be loaded."}
    }

    /// One disc and the two printed faces of one slimline promo insert.
    var hasTwoSidedPromoInsert: Bool {
        guard packaging == "slimjewel", let info=releaseInfo, info.format=="cd",
              info.formatText.range(of:"Promo",options:.caseInsensitive) != nil else{return false}
        return info.slots.filter{$0.hasPrefix("cd")} == ["cd"] && inputs.filter{!$0.reference}.count == 3
    }

    func partForConfirmedPackaging(_ part:String) -> String {
        hasTwoSidedPromoInsert && part=="back" ? "insert" : part
    }

    /// "Yes, this is right": record format, packaging and year, make slots, remember per folder.
    func confirmRelease() {
        guard let info=releaseInfo else{return}
        if info.format=="cd" || info.format=="vinyl" {mediaFormat=info.format}
        if releaseYear.trimmingCharacters(in:.whitespaces).isEmpty {releaseYear=info.year}
        var parts=info.format=="cd" && (packaging=="maxi" || hasTwoSidedPromoInsert) ? ["front","insert"] + info.slots.filter{$0.hasPrefix("cd")} : info.slots
        if info.format=="vinyl" && packaging=="gatefold" && !parts.contains("inside") {parts.insert("inside",at:min(2,parts.count))}
        if info.format=="vinyl" && packaging != "gatefold" {parts.removeAll{$0=="inside"}}
        let existing=Set(slots.map{$0.part})
        if arrangedCount==0 {
            for part in parts where !existing.contains(part) {
                let slot=addSlot(part:part)
                // a scan already named after this part (front.jpeg, cd.png …) goes into this slot at once
                if let item=unassignedInputs.first(where:{partFromName($0.url).map(partForConfirmedPackaging)==part}) {assign(item.id,to:slot)}
            }
        }
        releaseConfirmed=true;panel=nil
        releaseStatus="Release confirmed: \(info.artist) – \(info.title) (\(releaseYear))"
        if let url=releaseMemoryURL {
            let files=inputs.filter{!$0.reference}.map{$0.url.lastPathComponent}
            let saved=SavedRelease(discogs:discogs,year:releaseYear,packaging:packaging,format:mediaFormat,info:info,files:files,transparent:info.format=="vinyl" ? lightCorrection : nil)
            // other sets in the same folder are kept; a set with (partly) the same scans is replaced
            let others=savedReleases().filter{Set($0.files ?? []).isDisjoint(with:Set(files))}
            try? JSONEncoder().encode(others+[saved]).write(to:url)
        }
        if !unassignedInputs.isEmpty {   // Sleeve fills in by facts what is certain; you drag the rest
            suggestArrangement()
            DispatchQueue.main.asyncAfter(deadline:.now()+0.5) {[weak self] in if self?.panel==nil {self?.panel = .arrange}}
        }
    }
    func rejectRelease() {
        forgetRelease();discogs="";releaseStatus="Choose another release."
        findReleaseAdvice(recognize:(adviceArtist+adviceTitle+adviceBarcode+adviceCatalog).isEmpty)   // nothing to search with yet: read the scans
    }
    func skipRelease() {
        forgetRelease();discogs="";releaseConfirmed=true;panel=nil
        releaseStatus=mediaFormat=="auto" ? "No Discogs release. Choose CD or Vinyl to arrange the scans automatically." : "No Discogs release."
        suggestWhenFormatIsKnown()
    }
}

/// Part from the file name (fact): 'front.png', '2015_hold_me_front.png', 'Deena cd.jpg' …
/// The last word of the name (after _ - or a space) must be exactly a part.
func partFromName(_ url:URL)->String? {
    let stem=url.deletingPathExtension().lastPathComponent.lowercased()
    let last=stem.split(whereSeparator:{"_- ".contains($0)}).last.map(String.init) ?? stem
    return slotParts.contains(last) && last != "unknown" ? last : nil
}

struct SavedRelease: Codable {var discogs:String;var year:String;var packaging:String;var format:String;var info:ReleaseInfo?;var files:[String]?;var transparent:Bool?=nil}

extension StudioModel {
    /// The release confirmed for these scans. Per set of scans: a folder can hold several releases (for example promos in one folder).
    func rememberedRelease()->SavedRelease? {
        let names=Set(inputs.filter{!$0.reference}.map{$0.url.lastPathComponent})
        return savedReleases().first(where:{!names.isEmpty && names.isSubset(of:Set($0.files ?? []))})
    }
    /// Confirmed releases in the folder of the scans (old storage without a file list does not count).
    func savedReleases()->[SavedRelease] {
        guard let url=inputs.first.map({$0.url.deletingLastPathComponent().appendingPathComponent(".sleeve-release.json")}),let data=try? Data(contentsOf:url) else{return []}
        return (try? JSONDecoder().decode([SavedRelease].self,from:data)) ?? []
    }
}
