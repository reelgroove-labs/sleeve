import Foundation
import SwiftUI
@main struct ColourWorkflowChecks {
    @MainActor static func wait(_ model:StudioModel) async throws {
        let deadline=Date().addingTimeInterval(60)
        while model.busy {if Date()>deadline {model.cancel();throw NSError(domain:"ColourWorkflowTimeout",code:1)};try await Task.sleep(nanoseconds:100_000_000)}
        try check(model.errorMessage==nil,model.errorMessage ?? "")
    }
    @MainActor static func main() async {
        guard CommandLine.arguments.count==2 else {fputs("This is an internal test; start Sleeve.app.\n",stderr);return}
        do {try await run()} catch {fputs("Colour workflow check failed: \(error)\n",stderr);exit(1)}
    }
    static func check(_ condition: @autoclosure () -> Bool,_ message:String="Check failed") throws {
        if !condition() {throw NSError(domain:message,code:1)}
    }
    @MainActor static func run() async throws {
        let root=URL(fileURLWithPath:CommandLine.arguments[1]);try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
        let resources=Bundle.main.resourceURL!;let sample=resources.appendingPathComponent("Samples/Sample_sidea.png")
        let a=root.appendingPathComponent("record_sidea.png"),b=root.appendingPathComponent("record_sideb.png"),cover=root.appendingPathComponent("cover_front.png")
        for url in [a,b,cover] {try FileManager.default.copyItem(at:sample,to:url)}
        let original=try Data(contentsOf:sample)
        let interrupted=StudioModel(libraryDirectory:root.appendingPathComponent("Interrupted"))
        interrupted.inputs=[MediaItem(url:cover,part:"front")]
        interrupted.outputs=[MediaItem(url:a,part:"front"),MediaItem(url:b,part:"back",partial:true)]
        interrupted.showResults=true;interrupted.lastJobFolder=root
        let pending=interrupted.outputs
        for next in [WorkMode.colour,.names] {
            interrupted.changeMode(next)
            try check(interrupted.mode == .scans && interrupted.inputs.map(\.url)==[cover] && interrupted.outputs==pending)
            try check(interrupted.errorMessage != nil && interrupted.lastJobFolder==root,"Lost the resume state")
        }
        interrupted.openColourFromReview()
        try check(interrupted.reviewBeforeColour==nil && interrupted.mode == .scans)
        interrupted.outputs[1].partial=false
        interrupted.changeMode(.colour)
        try check(interrupted.mode == .colour && interrupted.inputs.map(\.url)==[a,b])
        interrupted.outputs=[MediaItem(url:cover,part:"front",source:a,partial:true,previousVersion:a)]
        try check(interrupted.colourTargets.first?.url==a,"An incomplete color copy replaced its source")
        interrupted.changeMode(.names)
        try check(interrupted.inputs.map(\.url)==[a,b],"A partial color result reached Rename")
        let model=StudioModel(libraryDirectory:root.appendingPathComponent("Library"))
        model.inputs=[MediaItem(url:cover,part:"front"),MediaItem(url:a,part:"sidea"),MediaItem(url:b,part:"sideb")]
        model.changeMode(.colour);model.referenceURL=resources.appendingPathComponent("Samples/Orange-reference.png")
        let reference=model.referenceURL
        model.referenceURL=nil
        model.reduceReflections=true; model.reflectionMaterial="clear"
        try check(model.canStart && model.colourActionTitle=="Reduce Reflections","A matching pair needs no reference photo")
        let reflectionSnapshot=model.captureWorkspace()
        model.setColourTarget(model.inputs[1].id,false)
        try check(!model.canStart,"One side cannot confirm a reflection")
        model.chooseColourKind("photo")
        try check(!model.reflecting && !model.canStart)
        model.restoreWorkspace(reflectionSnapshot)
        try check(model.reflecting && model.canStart && model.reflectionMaterial=="clear")
        model.reduceReflections=false
        try check(!model.canStart,"Ordinary color adjustment still requires a reference")
        model.referenceURL=reference
        model.outputFolder=nil
        try check(model.canStart,"Colour correction needs no separate output folder")
        try check(model.colourTargets.count==2 && model.colourCandidates.count==2)
        try check(model.colourActionTitle.contains("2 vinyl sides"))
        model.selectedID=model.inputs[0].id
        try check(model.colourTargets.count==2,"Viewing a sleeve must not change the colour selection")
        model.start();try await wait(model)
        try check(model.outputs.count==2 && model.outputs.allSatisfy{$0.part.hasPrefix("side")})
        try check(model.showResults && model.compare==0 && model.panel==nil,"Show the new result without opening a check window automatically")
        let firstA=model.outputs.first{$0.part=="sidea"}!.url
        let firstB=model.outputs.first{$0.part=="sideb"}!.url
        try check(colourKey(firstA.deletingLastPathComponent())==colourKey(root) && colourKey(firstB.deletingLastPathComponent())==colourKey(root),"Colour copies must be next to the source images")
        model.setColourTarget(model.inputs[1].id,false);model.strength=0.6
        try check(model.colourTargets.map{$0.part}==["sideb"])
        model.start();try await wait(model)
        try check(model.outputs.count==2 && model.outputs.first{$0.part=="sidea"}!.url==firstA,"Side A must not disappear when you adjust B again")
        try check(model.outputs.first{$0.part=="sideb"}!.url != firstB)
        try check(model.runs.last?.processedPaths?.count==1)
        let afterA=try Data(contentsOf:a),afterB=try Data(contentsOf:b),afterCover=try Data(contentsOf:cover)
        try check(afterA==original && afterB==original && afterCover==original)
        let saved=try JSONEncoder().encode(model.captureWorkspace());let snapshot=try JSONDecoder().decode(WorkspaceSnapshot.self,from:saved)
        let restored=StudioModel(libraryDirectory:root.appendingPathComponent("Restored"));restored.restoreWorkspace(snapshot)
        try check(restored.colourTargets.map{$0.part}==["sideb"])
        restored.changeMode(.names)
        try check(restored.inputs.count==3 && restored.inputs.contains{colourKey($0.url)==colourKey(cover)} && restored.inputs.contains{colourKey($0.url)==colourKey(firstA)},"The next step must keep sleeves and new vinyl colours together")
        // A failed colour step for the sleeve (nothing new made) shows the sleeve, not an empty list of new colours
        model.chooseColourKind("photo");model.referenceURL=resources.appendingPathComponent("Samples/Orange-reference.png")
        let before=model.outputs.count
        model.start();try? await wait(model)                                  // gives a message
        if model.outputs.count==before {try check(!model.showResults && model.selected != nil,"Without a new colour the original stays visible")}
        else {throw NSError(domain:"The test should not make a new sleeve colour",code:1)}
        model.errorMessage=nil
        model.newEdition()
        try check(model.strength==1 && model.colourLightness==0 && model.colourVividness==1,"A new release starts with the colour sliders at their start position")
        model.addURLs([a,b]);model.selectedID=model.inputs[0].id
        model.updateReference(true);try check(model.stateText=="2 source images · 1 references" || model.stateText=="1 source images · 1 references","Count after reference: "+model.stateText)
        model.removeSelected();try check(model.stateText=="1 source images · 0 references","Count after removing: "+model.stateText)
        let project=root.appendingPathComponent("Same.sleeveproject")
        model.rememberProject(URL(fileURLWithPath:project.path,isDirectory:false));model.rememberProject(URL(fileURLWithPath:project.path,isDirectory:true))
        try check(model.recentProjects.count==1,"A project is in the list once")
        let review=StudioModel(libraryDirectory:root.appendingPathComponent("ReviewReturn"))
        let front=MediaItem(url:cover,part:"front")
        var side=MediaItem(url:a,part:"sidea",source:b)
        side.scans=[b.path]
        side.assignmentEvidence="Recognised side A"
        side.verdict="DOUBT"
        side.why=["which way is up: no text could be read clearly"]
        side.choices=["keep","rotate90","rotate180","rotate270"]
        review.inputs=[MediaItem(url:b,part:"sidea",group:"original-slot")]
        review.outputs=[front,side]
        review.updateReview(front){$0.notes="Keep this note"}
        review.updateReview(side){$0.notes="Check the vinyl colour"}
        review.openColourFromReview()
        review.returnToScanReview()
        try check(review.showReview && review.outputs==[front,side],"Returning without an edit should retain both results")
        review.openColourFromReview()
        review.referenceURL=resources.appendingPathComponent("Samples/Orange-reference.png")
        review.start();try await wait(review)
        try check(review.outputs.count==1 && review.outputs[0].url != side.url)
        let savedReview=review.captureProject().workspace
        try check(savedReview.mode == .scans && savedReview.outputs.count==2,"Autosave must retain the scan review")
        review.returnToScanReview()
        let changed=review.outputs.first{$0.id==side.id}!
        try check(review.showReview && review.inputs.first?.group=="original-slot")
        try check(review.outputs.first==front && review.review(for:front).notes=="Keep this note")
        try check(changed.url != side.url && changed.previousVersion==side.url && changed.source==side.source)
        try check(changed.assignmentEvidence==side.assignmentEvidence && review.review(for:changed).notes=="Check the vinyl colour")
        try check(!review.review(for:changed).completed,"The new colour image must still be reviewed")
        let beforeTurn=try Data(contentsOf:changed.url)
        review.decide(changed,"rotate90");try await wait(review)
        try check(review.outputs.count==2 && review.outputs.first==front,"Turning a color copy must replace its review row")
        let turned=review.outputs.last!
        try check(turned.previousVersion==changed.url && turned.verdict=="GOOD")
        try check(turned.colourSource==changed.colourSource && turned.scans==side.scans)
        try check(review.review(for:turned).audit?.colourApplied==true && review.review(for:turned).notes=="Check the vinyl colour")
        try check(!review.review(for:turned).completed)
        let retainedColour=try Data(contentsOf:changed.url)
        try check(retainedColour==beforeTurn,"The previous color copy must be kept")
        print("Both sides at once, sleeves excluded, new colours visible at once, results stay together and originals are identical.")
    }
}
