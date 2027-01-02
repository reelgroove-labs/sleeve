import SwiftUI
import AppKit
import ImageIO

struct StudioDustStroke:Codable {
    let radius:Int
    var points:[[Double]]
}

struct StudioScanRecipe:Codable {
    var inputs:[MediaItem]
    var discogs:String
    var variant:String
    var useNames:Bool
    var useColour:Bool
    var labelExpandMM:Int? = nil
}
struct StudioEditingSession {
    var workspace:WorkspaceSnapshot
    var target:MediaItem
    var retry:Bool
}
extension StudioModel {
    func openCrop(_ item:MediaItem) {
        guard !busy,!queueRunning,activeQueueID==nil else{return}
        cropTarget=item;panel = .crop
    }
    func openRetry(_ item:MediaItem) {
        guard !busy,!queueRunning,activeQueueID==nil else{return}
        retryTarget=item;panel = .retry
    }
    func originalScanRun(for item:MediaItem)->StudioRun? {
        func key(_ url:URL)->String{url.resolvingSymlinksInPath().standardizedFileURL.path}
        var urls:Set<String>=[key(item.url)];if let source=item.source{urls.insert(key(source))}
        for run in runs.reversed() where run.success {
            let matching=run.workspace.outputs.filter{urls.contains(key($0.url))}
            if !matching.isEmpty && (run.processedPaths==nil || matching.contains{run.processedPaths!.map{key($0)}.contains(key($0.url))}) && (run.action=="scan" || (run.action==nil && run.workspace.mode == .scans)) {return run}
            for previous in matching {if let source=previous.source{urls.insert(key(source))};if let old=previous.previousVersion{urls.insert(key(old))}}
        }
        return nil
    }
    func scanSettings(for item:MediaItem)->WorkspaceSnapshot {
        guard let run=originalScanRun(for:item) else {return captureWorkspace()}
        var value=run.workspace
        if let recipe=run.scanRecipe {value.inputs=recipe.inputs;value.discogs=recipe.discogs;value.variant=recipe.variant;value.useNames=recipe.useNames;value.useColour=recipe.useColour;value.enlargeLabel=(recipe.labelExpandMM ?? 0)==1}
        return value
    }
    func retrySources(for item:MediaItem,settings:WorkspaceSnapshot) -> Set<URL> {
        let sources=settings.inputs.filter{!$0.reference}
        func key(_ url:URL) -> String {url.resolvingSymlinksInPath().standardizedFileURL.path}
        if let scans=item.scans,!scans.isEmpty {
            // The bridge records the actual scans for this output, even if the
            // source was auto-assigned or a previous retry used different files.
            let paths=Set(scans.map{key(URL(fileURLWithPath:$0))})
            let matches=sources.filter{paths.contains(key($0.url))}
            guard matches.count==paths.count,Set(matches.map{key($0.url)})==paths else{return []}
            return Set(matches.map(\.url))
        }
        // Older results may lack scan paths. Only preselect an unambiguous slot.
        let candidates=sources.filter{$0.part==item.part}
        let group=item.group ?? item.source.flatMap{source in candidates.first{key($0.url)==key(source)}?.group}
        if let group,!group.isEmpty {
            return Set(candidates.filter{$0.group==group}.map(\.url))
        }
        if let occurrence=item.occurrence,candidates.allSatisfy({$0.occurrence != nil}) {
            let matches=candidates.filter{$0.occurrence==occurrence}
            if Set(matches.map(\.group)).count==1 {return Set(matches.map(\.url))}
        }
        guard settings.outputs.filter({$0.part==item.part}).count<=1,
              candidates.count==1 || (candidates.first?.group?.isEmpty==false && Set(candidates.map(\.group)).count==1)
        else{return []}
        return Set(candidates.map(\.url))
    }
    func prepareEditing(_ item:MediaItem,retry:Bool)->Bool {
        guard !busy,!queueRunning,activeQueueID==nil else{return false}
        if outputFolder==nil{chooseOutput();guard outputFolder != nil else{return false}}
        // Preserve the initial result too, including an imported image with no run history.
        runs.append(StudioRun(label:"Previous version · "+partLabel(item.part),success:true,workspace:captureWorkspace(),action:"snapshot"))
        editingSession=StudioEditingSession(workspace:captureWorkspace(),target:item,retry:retry)
        lastEditingWasRetry=retry;panel=nil
        return true
    }
    func saveCircle(target:MediaItem,source:URL,signature:String,x:Double,y:Double,diameter:Double,part:String) {
        guard prepareEditing(target,retry:false) else{return}
        launch(action:"manualCrop",rowsOverride:[MediaItem(url:source,part:part)],extra:["sourceSignature":signature,"cropX":x,"cropY":y,"cropDiameter":diameter,"cropPart":part])
        if !busy && editingSession != nil {finishEditing(success:false);lastEditingWasRetry=false}
    }
    func openCDDustSpots(_ item:MediaItem) {
        guard !busy,!queueRunning,activeQueueID==nil else{return}
        cropTarget=item
        panel = .cdSpots
    }
    func saveCDDustSpots(_ item:MediaItem,signature:String,strokes:[StudioDustStroke]) {
        guard let data=try? JSONEncoder().encode(strokes),
              let entries=try? JSONSerialization.jsonObject(with:data),
              prepareEditing(item,retry:false) else{return}
        var request:[String:Any]=["dustStrokes":entries,"sourceSignature":signature,"scans":item.scans ?? []]
        if let source=item.dustSource {request["dustSource"]=source.path}
        launch(action:"cdSpot",rowsOverride:[item],extra:request)
        if !busy && editingSession != nil {finishEditing(success:false);lastEditingWasRetry=false}
    }
    func cleanCDDust(_ item:MediaItem,strength:String) {
        guard ["cd","cd1","cd2"].contains(item.part),!item.partial,
              item.verdict == nil || item.verdict == "GOOD",prepareEditing(item,retry:false) else{return}
        launch(action:"cdDust",rowsOverride:[item],extra:["cdDust":strength,
               "dustSource":(item.dustSource ?? item.url).path,"scans":item.scans ?? []])
        if !busy && editingSession != nil {finishEditing(success:false);lastEditingWasRetry=false}
    }
    func retryPart(target:MediaItem,sources:[MediaItem],settings:WorkspaceSnapshot,seamLevel:Bool=false,levelVinyl:Bool=false) {
        guard !sources.isEmpty,prepareEditing(target,retry:true) else{return}
        let rows=sources.map{MediaItem(url:$0.url,part:target.part,occurrence:target.occurrence)}
        // these details belong to the release of the original run, not to another link you filled in since
        if settings.discogs != discogs,let format=settings.mediaFormat {
            mediaFormat=format;releaseYear=settings.releaseYear ?? "";packaging=settings.packaging ?? "auto";lightCorrection=settings.lightCorrection ?? false;enlargeLabel=settings.enlargeLabel ?? false
        }
        // one part on its own does not show that the release is a CD
        if mediaFormat=="auto" && settings.inputs.contains(where:{!$0.reference && $0.part.hasPrefix("cd")}) {mediaFormat="cd"}
        processCover=settings.processCover;processDisc=settings.processDisc
        launch(action:"scan",rowsOverride:rows,extra:["rerunPart":target.part,"earlier":[target.url,target.source,target.previousVersion].compactMap{$0?.path},"releaseScans":settings.inputs.filter{!$0.reference}.map{$0.url.path},"discogs":settings.discogs,"variant":settings.variant,"useNames":settings.useNames,"useColour":settings.useColour,"seamLevel":seamLevel,"levelVinyl":levelVinyl])
        if !busy && editingSession != nil {finishEditing(success:false);lastEditingWasRetry=false}
    }
    @discardableResult func finishEditing(success:Bool)->Bool {
        guard let session=editingSession else{return false}
        let produced=outputs;let newReviews=reviews;let destination=lastJobFolder
        let messages=warnings;let log=logText;let state=stateText;let error=errorMessage
        restoreWorkspace(session.workspace)
        warnings=messages;logText=log;stateText=state;errorMessage=error
        if success,produced.count==1 {
            var replacement=produced[0];replacement.id=session.target.id;replacement.previousVersion=activeAction=="cdDust" ? replacement.dustSource ?? session.target.url : session.target.url;replacement.colourSource=session.target.colourSource
            if session.retry{replacement.part=session.target.part}
            if let index=outputs.firstIndex(where:{$0.id==session.target.id}) {outputs[index]=replacement}else{outputs.append(replacement)}
            if let record=newReviews[replacement.url.path]{reviews[replacement.url.path]=record}
            selectedID=replacement.id;showResults=true;compare=0.5;lastJobFolder=destination
        } else {selectedID=session.target.id}
        editingSession=nil
        return true
    }
}
