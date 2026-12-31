import Foundation
import SwiftUI
@main struct ModelChecks {
    @MainActor static func main() async throws {
        // A Mac with an older Python, user site or existing CD worker must use our bundle.
        let runtime = Process()
        var inherited = ProcessInfo.processInfo.environment
        for key in ["PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "__PYVENV_LAUNCHER__", "SLEEVE_IMAGE_PYTHON"] {
            inherited[key] = "/tmp/wrong-runtime"
        }
        try SleeveImageRuntime.configure(runtime, environment:inherited)
        // Foundation can represent a bundle-relative URL as an absolute URL.
        let packagedPython = Bundle.main.resourceURL!.appendingPathComponent("ImageRuntime/bin/python3.11")
        precondition(runtime.executableURL?.absoluteURL == packagedPython.absoluteURL)
        runtime.arguments = ["-c", """
            import os, sys, cv2, numpy, PIL, scipy, site, subprocess
            assert not site.ENABLE_USER_SITE and sys.dont_write_bytecode
            assert sys.version_info[:3] == (3, 11, 18)
            assert (cv2.__version__, numpy.__version__, PIL.__version__, scipy.__version__) == ('4.12.0','2.0.2','11.3.0','1.15.3')
            # macOS may shorten /private/tmp to /tmp when launching a child.
            assert os.path.samefile(os.environ['SLEEVE_IMAGE_PYTHON'], sys.executable)
            subprocess.check_call([sys.executable, '-c', 'import cv2,site; assert cv2.__version__=="4.12.0" and not site.ENABLE_USER_SITE'])
            """]
        try runtime.run()
        runtime.waitUntilExit()
        precondition(runtime.terminationStatus == 0)
        // A lingering subprocess may hold stdout open after the bridge exits.
        let bridge = Process()
        bridge.executableURL = URL(fileURLWithPath:"/bin/sh")
        bridge.arguments = ["-c", #"sleep 5 & printf '%s\n' '{"event":"warning","message":"Folded cover split: DOUBT"}' '{"event":"complete","message":"Finished"}'; exit 0"#]
        var bridgeEvents:[String] = []
        var bridgeStatus:Int32?
        let bridgeReader = PipeReader { event in
            DispatchQueue.main.async { bridgeEvents.append(event.event) }
        }
        try startBridgeProcess(bridge, reader:bridgeReader) { status in
            DispatchQueue.main.async { bridgeStatus=status }
        }
        let bridgeDeadline = Date().addingTimeInterval(3)
        while bridgeStatus == nil && Date() < bridgeDeadline {
            try await Task.sleep(nanoseconds:20_000_000)
        }
        precondition(bridgeStatus==0 && bridgeEvents==["warning","complete"],
                     "Bridge completion must drain events without waiting for a descendant to close stdout")
        let model=StudioModel(libraryDirectory:FileManager.default.temporaryDirectory.appendingPathComponent("StudioModelChecks-"+UUID().uuidString))
        // projects from before 0.5.70
        let old=#"{"mode":"Kleur aanpassen","verdict":"GOED","logText":"a \"GOED\" b"}"#
        let upgraded=String(decoding:StudioLegacy.upgrade(Data(old.utf8)),as:UTF8.self)
        precondition(upgraded==#"{"mode":"colour","verdict":"GOOD","logText":"a \"GOED\" b"}"#,"Old project not upgraded: "+upgraded)
        precondition((try? JSONDecoder().decode([WorkMode].self,from:StudioLegacy.upgrade(Data(#"["Scans verwerken","Kleur aanpassen","Namen aanpassen"]"#.utf8))))==[.scans,.colour,.names],"Old work modes not read")
        for (name,part) in [("release_sidea_color.png","sidea"),("release_sidea_kleur.png","sidea"),("release_sideb_2_kleur_3.png","sideb"),("release_cd1.png","cd1"),("release_front.png","front")] {
            precondition(model.inferredPart(name)==part,"Part lost: "+name)
        }
        let source=URL(fileURLWithPath:"/tmp/studio-source_sidea.png")
        model.inputs=[MediaItem(url:source,part:"sidea")];model.mode = .colour
        model.receive(BridgeEvent(event:"outputs",files:[BridgeFile(path:"/tmp/studio-result_sidea_kleur.png",source:source.path)]))
        model.selectList(true)
        precondition(model.selectedInput?.part=="sidea","Source link lost after a colour proposal")
        model.changeMode(.names)
        precondition(model.inputs.first?.part=="sidea","Part lost when switching workspace")
        precondition(model.inputs.first?.url.path=="/tmp/studio-result_sidea_kleur.png","The next step does not use the result")
        model.receive(BridgeEvent(event:"references",files:[BridgeFile(path:"/tmp/photo.png")]))
        precondition(model.referenceURL==nil,"A reference photo must be chosen on purpose")
        model.receive(BridgeEvent(event:"progress",fraction:0.37,index:2,total:6,phase:"Building image"))
        precondition(model.measuredProgress==0.37 && model.currentPart==2 && model.totalParts==6)
        model.receive(BridgeEvent(event:"progress",fraction:nil,index:2,total:6,phase:"Saving image"))
        precondition(model.measuredProgress==nil && model.progressPhase=="Saving image","No fake percentage while saving")
        let candidate=ReleaseCandidate(id:33664818,title:"Anouk - Set This Thing On Fire",year:"2025",country:"Netherlands",format:"Vinyl",catno:"758 888-3",variant:"Orange",url:"https://www.discogs.com/release/33664818",reasons:["Barcode matches"])
        model.discogs="https://www.discogs.com/release/123"
        model.adviceCandidates=[candidate]
        precondition(model.discogs.hasSuffix("123"),"A proposal must not replace an existing choice")
        model.chooseRelease(candidate)
        precondition(model.discogs==candidate.url)
        var unsafe=candidate;unsafe.url="https://example.com/release/33664818";model.chooseRelease(unsafe)
        precondition(model.discogs==candidate.url)
        // Slots: dragging decides the arrangement; Suggest only fills what is still free.
        let arrange=StudioModel(libraryDirectory:FileManager.default.temporaryDirectory.appendingPathComponent("StudioArrangeChecks-"+UUID().uuidString))
        let reportedPack=ReleaseInfo(id:1,url:"https://www.discogs.com/release/1",artist:"Artist",title:"Single",year:"2005",country:"",label:"",catno:"",format:"cd",formatText:"",qty:1,colour:"",packaging:"digipak",packagingLabel:"Digipak",packagingFromDiscogs:true,sides:[],slots:[])
        arrange.applyReleaseInfo(reportedPack)
        precondition(arrange.packaging=="digipak","From Discogs still applies the reported packaging")
        arrange.chooseScanPackaging("maxi")
        arrange.applyReleaseInfo(reportedPack)
        precondition(arrange.packaging=="maxi" && arrange.releaseInfo==reportedPack,
                     "A Discogs response must retain a packaging choice made during lookup")
        arrange.packaging="auto";arrange.mediaFormat="auto";arrange.releaseInfo=nil
        let scans=(1...6).map{MediaItem(url:URL(fileURLWithPath:"/tmp/arrange/Scan \($0).jpeg"))}
        arrange.inputs=scans+[MediaItem(url:URL(fileURLWithPath:"/tmp/arrange/Scan 7.jpeg"),reference:true)]
        precondition(arrange.unassignedInputs.count==6 && arrange.slots.isEmpty,"Start: everything free, a reference does not count")
        let sideA=arrange.addSlot(part:"sidea");let front=arrange.addSlot(part:"front")
        precondition(arrange.slots.count==2 && arrange.slots.allSatisfy{$0.items.isEmpty},"Empty slots visible")
        for item in scans[0...1] {arrange.assign(item.id,to:sideA)}
        arrange.assign(scans[2].id,to:front)
        precondition(arrange.inputs[0].part=="sidea" && arrange.inputs[2].part=="front","A scan gets the part of its slot")
        precondition(arrange.slots.map{$0.items.count}==[2,1],"Slots with scans in order")
        arrange.setSlotPart(sideA,"sideb")
        precondition(arrange.inputs[0].part=="sideb" && arrange.inputs[1].part=="sideb","The part of the whole slot changes")
        arrange.unassign(scans[2].id)
        precondition(arrange.inputs[2].group==nil && arrange.inputs[2].part=="unknown" && arrange.slots.contains(where:{$0.id==front && $0.items.isEmpty}),"Last scan removed: the slot stays, empty")
        // A proposal does not overwrite your own arrangement
        arrange.applySuggestion([SuggestedGroup(files:["/tmp/arrange/Scan 1.jpeg","/tmp/arrange/Scan 4.jpeg","/tmp/arrange/Scan 5.jpeg"],part:"sidea")])
        precondition(arrange.inputs[0].group==sideA,"Your own slot stays")
        precondition(arrange.inputs[3].group != nil && arrange.inputs[3].group==arrange.inputs[4].group && arrange.inputs[3].part=="sidea","Free scans from the proposal together in a new slot")
        precondition(arrange.unassignedInputs.map{$0.title}==["Scan 3.jpeg","Scan 6.jpeg"],"The rest stays free")
        arrange.applySuggestion([SuggestedGroup(files:["/tmp/arrange/Scan 6.jpeg"],part:"unknown")])
        precondition(arrange.arrangementProgress=="4 of 6 scans assigned · 2 to review","Unidentified scans must count as needing review")
        arrange.removeSlot(sideA)
        precondition(arrange.inputs[0].group==nil && arrange.inputs[1].group==nil,"Slot removed: scans free again")
        arrange.clearArrangement()
        precondition(arrange.arrangedCount==0 && arrange.emptySlots.isEmpty && arrange.inputs[6].reference,"Clearing keeps references")
        arrange.applySuggestion([
            SuggestedGroup(files:["/tmp/arrange/Scan 2.jpeg"],part:"cd"),
            SuggestedGroup(files:["/tmp/arrange/Scan 3.jpeg"],part:"reference"),
        ])
        precondition(arrange.inputs[2].reference && arrange.inputs[2].group==nil,
                     "An identical disc scan remains in the project as an unprocessed reference")
        precondition(arrange.slots.count==1 && arrange.slots.first?.part=="cd","No second disc slot for a duplicate")
        let inlay=arrange.addSlot(part:"inlay")
        arrange.applySuggestion([SuggestedGroup(files:["/tmp/arrange/Scan 1.jpeg"],part:"front")])
        precondition(arrange.emptySlots.contains(where:{$0.id==inlay}),"Keep empty slots for scans still to assign")
        arrange.applySuggestion([SuggestedGroup(files:["/tmp/arrange/Scan 4.jpeg"],part:"unknown"),
                                 SuggestedGroup(files:["/tmp/arrange/Scan 5.jpeg","/tmp/arrange/Scan 6.jpeg"],part:"insert")])
        precondition(arrange.unassignedInputs.isEmpty && arrange.emptySlots.count==1,
                     "Keep empty slots when a scan still needs a part")
        let unknown=arrange.slots.first(where:{$0.part=="unknown"})!
        arrange.removeSlot(unknown.id)
        arrange.applySuggestion([SuggestedGroup(files:["/tmp/arrange/Scan 4.jpeg"],part:"back")])
        precondition(arrange.emptySlots.isEmpty && arrange.arrangedCount==5 && arrange.inputs[2].reference,
                     "A complete automatic arrangement removes only unused slots")
        arrange.addSlot(part:"inlay")
        precondition(arrange.emptySlots.count==1,"Manually added slots remain available")
        print("Arrangement: slots, drag, suggestion without overwriting, clear.")

        let retry=StudioModel(libraryDirectory:FileManager.default.temporaryDirectory.appendingPathComponent("Retry-"+UUID().uuidString))
        retry.inputs=Array(scans.prefix(3))
        let manual=retry.addSlot(part:"unknown")
        retry.assign(scans[2].id,to:manual)
        retry.applySuggestion([SuggestedGroup(files:scans[0...1].map{$0.url.path},part:"unknown",why:"No photo")])
        precondition(retry.unassignedInputs.isEmpty && retry.pendingAutomaticScans.count==2)
        retry.applySuggestion([SuggestedGroup(files:[scans[0].url.path,scans[2].url.path],part:"front"),
                               SuggestedGroup(files:[scans[1].url.path],part:"back")])
        precondition(retry.inputs.map(\.part)==["front","back","unknown"] && retry.inputs[2].group==manual)
        precondition(retry.pendingAutomaticScans.isEmpty && retry.slotNotes.count==2)

        try checkFolderMemory()

        func progressEvent(_ json:String) throws -> BridgeEvent {
            try JSONDecoder().decode(BridgeEvent.self,from:Data(json.utf8))
        }
        let totalStart=Date(timeIntervalSince1970:10)
        model.startedAt=totalStart
        model.receive(try progressEvent(#"{"event":"partStarted","partID":"one","part":"front"}"#))
        let frontStart=model.partTimers[0].started
        model.receive(try progressEvent(#"{"event":"partStarted","partID":"two","part":"cd"}"#))
        let discStart=model.partTimers[1].started
        model.receive(try progressEvent(#"{"event":"partFinished","partID":"one"}"#))
        model.receive(try progressEvent(#"{"event":"partStarted","partID":"three","part":"back"}"#))
        precondition(model.partTimers.map(\.part)==["cd","back"] && model.partTimers[0].started==discStart
                     && model.partTimers[1].started>=frontStart && model.startedAt==totalStart,
                     "Each processing part has its own clock and total time is unaffected")
        model.receive(try progressEvent(#"{"event":"partFinished","partID":"two"}"#))
        model.receive(try progressEvent(#"{"event":"partFinished","partID":"three"}"#))
        precondition(model.partTimers.isEmpty,"No part clock remains after the workers finish")
        // Another link is another release: nothing of the old one may end up in names or sizes
        func release(_ link:String)->StudioModel {
            let m=StudioModel(libraryDirectory:FileManager.default.temporaryDirectory.appendingPathComponent("StudioReleaseChecks-"+UUID().uuidString))
            m.discogs=link;m.releaseYear="2003";m.packaging="digipak";m.mediaFormat="cd";m.releaseConfirmed=true
            m.releaseInfo=ReleaseInfo(id:1,url:link,artist:"A",title:"T",year:"2003",country:"",label:"",catno:"",format:"cd",formatText:"",qty:1,colour:"",packaging:"digipak",packagingLabel:"",packagingFromDiscogs:true,sides:[],slots:[])
            return m
        }
        let other=release("https://www.discogs.com/release/1")
        other.discogs="https://www.discogs.com/release/1-A-T"
        precondition(other.releaseConfirmed && other.releaseYear=="2003","The same release written differently stays confirmed")
        other.discogs="https://www.discogs.com/release/2"
        precondition(other.releaseInfo==nil && !other.releaseConfirmed && other.releaseYear.isEmpty && other.mediaFormat=="auto" && other.packaging=="auto","Details of the old release stayed after another link")
        let skipped=release("https://www.discogs.com/release/1");skipped.skipRelease()
        precondition(skipped.releaseInfo==nil && skipped.discogs.isEmpty && skipped.releaseConfirmed,"Not on Discogs must not keep a release")
        skipped.chooseScanPackaging("maxi")
        precondition(skipped.mediaFormat=="cd" && skipped.packaging=="maxi","Choosing Maxi single must select the CD format")
        skipped.chooseScanFormat("vinyl")
        precondition(skipped.packaging=="auto","Vinyl must not retain Maxi single packaging")
        // Opening a project keeps what was saved, also the names that were fetched
        let saved=release("https://www.discogs.com/release/1");saved.variant="promo"
        saved.proposals=[NameProposal(source:"/tmp/a.png",newName:"b.png",part:"front",size:1,mtime:1)]
        let snapshot=saved.captureWorkspace();let opened=release("https://www.discogs.com/release/9");opened.restoreWorkspace(snapshot)
        precondition(opened.proposals.count==1 && opened.releaseConfirmed && opened.releaseYear=="2003","A restored project lost its names or release")
        opened.suggesting=true;opened.newEdition()
        precondition(!opened.suggesting,"A new release must not wait for the suggestion of the previous one")
        let generation=model.adviceGeneration
        model.adviceArtist="Anouk";model.adviceTitle="Set This Thing On Fire"
        precondition(model.discogsSearchURL?.host=="www.discogs.com")
        model.cancelReleaseAdvice(clear:true)
        precondition(model.adviceGeneration != generation && model.adviceCandidates.isEmpty && model.adviceArtist.isEmpty)
        model.inputs=[MediaItem(url:URL(fileURLWithPath:"/tmp/front.png"),part:"front"),MediaItem(url:source,part:"sidea")]
        model.mode = .scans;model.changeMode(.colour)
        precondition(model.colourScope=="vinyl" && model.colourTargets.count==1,"Records are chosen without including the sleeve")
        model.colourScope="photo";model.resetColourSelection()
        precondition(model.colourTargets.first?.part=="front","A sleeve is chosen separately")
        precondition(model.inferredPart("Scan 12_hoes.png")=="unknown")
        precondition(partLabel("unknown")=="Unassigned")
        model.outputs=[];model.inputs=[MediaItem(url:source,part:"front")]
        model.receive(BridgeEvent(event:"outputs",files:[BridgeFile(path:"/tmp/Scan 12_hoes.png",source:source.path)]))
        precondition(model.outputs[0].part=="unknown","A provisional source role is not a recognised result part")
        let legacy=MediaItem(url:URL(fileURLWithPath:"/tmp/Scan 12_hoes.png"),part:"front",partial:true)
        precondition(model.repairLegacyResultPart(legacy).part=="unknown","An old aborted result must not return as a front")
        let named=MediaItem(url:URL(fileURLWithPath:"/tmp/release_front.png"),part:"front",partial:true)
        precondition(model.repairLegacyResultPart(named).part=="front","An explicit part name must be kept")
        model.receive(BridgeEvent(event:"progress",fraction:0.5,index:2,total:6,phase:"Finishing transitions",scope:"component",unitsDone:4,unitsTotal:8,completedParts:1,detail:"4 part scans"))
        let oldDate=Date(timeIntervalSince1970:1);model.phaseStartedAt=oldDate
        model.receive(BridgeEvent(event:"progress",fraction:0.75,index:2,total:6,phase:"Finishing transitions",scope:"component",unitsDone:6,unitsTotal:8))
        precondition(model.phaseStartedAt==oldDate && model.completedParts==1 && model.progressUnitsDone==6)
        model.receive(BridgeEvent(event:"progress",phase:"Saving image",scope:"component"))
        precondition(model.measuredProgress==nil && model.phaseStartedAt != oldDate && model.progressUnitsDone==nil)
        model.receive(BridgeEvent(event:"progress",total:6,phase:"Making names",scope:"finishing",completedParts:6))
        precondition(model.currentPart==nil && model.completedParts==6 && model.progressDetail.isEmpty)
        precondition(durationText(500)=="8:20" && durationText(3661)=="1:01:01")
        model.inputs=[];model.outputs=[];model.mode = .scans;model.changeMode(.colour)
        precondition(model.colourScope=="vinyl","Without images, start with vinyl by default")
        model.referenceURL=URL(fileURLWithPath:"/tmp/plate-reference.png");model.chooseColourKind("photo")
        precondition(model.referenceURL==nil,"A record reference must not be used on a sleeve automatically")
        model.receive(BridgeEvent(event:"progress",index:1,total:6,phase:"Opening scans",scope:"component",activeParts:3,detail:"4 part scans"))
        let firstStart=Date(timeIntervalSince1970:100);model.phaseStartedAt=firstStart
        model.receive(BridgeEvent(event:"progress",index:2,total:6,phase:"Opening scans",scope:"component",activeParts:3,detail:"8 part scans"))
        model.receive(BridgeEvent(event:"progress",fraction:0.5,index:1,total:6,phase:"Opening scans",scope:"component",activeParts:3))
        precondition(model.activePartCount==3 && model.currentPart==1 && model.phaseStartedAt==firstStart,"Parallel step time must stay right per part")
        precondition(model.progressDetail=="4 part scans","Details must belong to the current part")
        model.receive(BridgeEvent(event:"progress",phase:"Finishing",scope:"finishing",activeParts:1))
        precondition(model.activePartCount==1 && model.currentPart==nil)
        let checkRoot=URL(fileURLWithPath:CommandLine.arguments[1])
        try FileManager.default.createDirectory(at:checkRoot,withIntermediateDirectories:true)
        let broken=checkRoot.appendingPathComponent("invalid.png")
        try Data("not an image".utf8).write(to:broken)
        let sample=Bundle.main.resourceURL!.appendingPathComponent("Samples/Sample_sidea.png")
        let failed=StudioModel(libraryDirectory:checkRoot.appendingPathComponent("Library"))
        failed.inputs=[MediaItem(url:broken,part:"sidea")];failed.outputFolder=checkRoot
        failed.discogs="";failed.useNames=false;failed.useColour=false
        failed.launch(action:"scan")
        precondition(failed.busy,"The checked error must run through a real process")
        failed.receive(BridgeEvent(event:"outputs",files:[BridgeFile(path:sample.path,source:broken.path,partial:true,part:"front")]))
        let deadline=Date().addingTimeInterval(15)
        while failed.busy {
            if Date()>deadline {failed.cancel();fatalError("Error handling hung")}
            try await Task.sleep(nanoseconds:20_000_000)
        }
        precondition(failed.showResults && !failed.showReview && failed.errorMessage != nil,"An error must be visible before the final check opens")
        precondition(failed.outputs.count==1 && failed.outputs[0].partial,"Saved partial output must stay available")
        print("Model checks passed: parts, source link, next step, reference choice.")
    }

    @MainActor static func checkFolderMemory() throws {
        let folder=FileManager.default.temporaryDirectory.appendingPathComponent("Folder-"+UUID().uuidString)
        try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
        defer {try? FileManager.default.removeItem(at:folder)}
        let files=(1...5).map{folder.appendingPathComponent("s\($0).tif")}
        for file in files {try Data("test".utf8).write(to:file)}
        let reference=files[3]
        func stamp(_ url:URL)->String {
            var info=stat()
            precondition(lstat(url.path,&info)==0)
            func ns(_ t:timespec)->Int64 {Int64(t.tv_sec)*1_000_000_000+Int64(t.tv_nsec)}
            return "\(info.st_ino):\(info.st_size):\(ns(info.st_mtimespec)):\(ns(info.st_ctimespec))"
        }
        let data:[String:Any]=[
            "scan_groups":[["part":"front","files":["s1.tif"]],["part":"","files":["s2.tif"]],
                           ["part":"unknown","files":["s3.tif"]]],
            "reference_files":["s4.tif","s5.tif"],
            "reference_stamps":["s4.tif":stamp(reference)]
        ]
        try JSONSerialization.data(withJSONObject:data).write(to:folder.appendingPathComponent(".sleeve-references.json"))
        let model=StudioModel(libraryDirectory:folder.appendingPathComponent("library"))
        model.restoringProject=true
        model.addURLs(files)
        precondition(model.slots.count==1 && model.inputs[0].part=="front")
        precondition(model.unassignedInputs.map(\.title)==["s2.tif","s3.tif"])
        precondition(model.inputs.filter(\.reference).map(\.title)==["s4.tif","s5.tif"])
        for url in files[3...4] {try Data("next".utf8).write(to:url,options:.atomic)}
        model.inputs=[]
        model.addURLs(files)
        precondition(!model.inputs.contains(where:\.reference) && model.unassignedInputs.count==4,
                     "Replacements must return to the tray, including legacy references")
        let split=["scan_groups":[["part":"front","files":["s1.tif","s2.tif"]],
                                  ["part":"front","files":["s3.tif","s4.tif"]],
                                  ["part":"back","files":["s5.tif"]]]]
        try JSONSerialization.data(withJSONObject:split).write(to:folder.appendingPathComponent(".sleeve-references.json"))
        model.inputs=[]
        model.addURLs(files)
        precondition(model.unassignedInputs.count==4 && model.slots.map(\.part)==["back"],
                     "A split saved front must be offered for sorting without losing the back")
        model.inputs=[]
        model.addURLs(Array(files.prefix(2)))
        precondition(model.slots.map(\.part)==["front"],"Disjoint saved sets in one folder are independent")
        let saved=folder.appendingPathComponent(".sleeve-references.json")
        let detail:[String:Any]=["part":"front","files":["s4.tif"]]
        let stack:[String:Any]=["part":"front","files":["s1.tif","s2.tif","s3.tif"]]
        for first in [["part":"front","files":["s1.tif"]] as [String:Any],stack] {
            try JSONSerialization.data(withJSONObject:["scan_groups":[first,detail]]).write(to:saved)
            model.inputs=[]
            model.addURLs(files)
            precondition(model.slots.isEmpty,"No duplicate fronts on file count alone")
        }
        model.inputs=[]
        model.addURLs(Array(files.prefix(3)))
        model.addURLs([files[3]])
        precondition(model.slots.count==1 && model.unassignedInputs.map(\.title)==["s4.tif"],
                     "Importing a second front later may not bypass conflict detection")
        var window=detail
        window["window_detail_stamps"]=Dictionary(uniqueKeysWithValues:files.prefix(4).map{($0.lastPathComponent,stamp($0))})
        try JSONSerialization.data(withJSONObject:["scan_groups":[stack,window]]).write(to:saved)
        model.inputs=[]
        model.addURLs(files)
        precondition(model.slots.map(\.part)==["front","front"] && model.slots.map{$0.items.count}==[3,1],
                     "A confirmed window and its front must remain separate")
        model.inputs=[]
        model.addURLs([files[3]])
        precondition(model.slots.isEmpty,"A window detail alone is not a front")
        try Data("next".utf8).write(to:files[3],options:.atomic)
        model.inputs=[]
        model.addURLs(files)
        precondition(model.slots.isEmpty,"A replaced scan is no longer a confirmed window")
        print("Folder memory: slots, conflicts, confirmed windows and reference identity checked.")
    }
}
