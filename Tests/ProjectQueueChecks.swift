import Foundation
import SwiftUI
import CryptoKit

@main struct ProjectQueueChecks {
    @MainActor static func waitForIdle(_ model:StudioModel) async throws {
        // Ample: it takes longer next to heavy processing. On a
        // time-out stop properly (exit 1), no crash with a macOS dialog.
        let deadline=Date().addingTimeInterval(120)
        while model.busy || model.queueRunning {
            if Date()>deadline {model.cancel();fputs("Queue test hung\n",stderr);exit(1)}
            try await Task.sleep(nanoseconds:50_000_000)
        }
    }
    @MainActor static func checkProjectSaveFailure(_ root: URL, source: URL, otherProject: URL) async throws {
        let files = FileManager.default
        let model = StudioModel(libraryDirectory: root.appendingPathComponent("SaveFailureLibrary"))
        model.inputs = [MediaItem(url: source, part: "front", group: "saved-slot")]
        model.selectedID = model.inputs[0].id
        model.slotNotes = ["saved-slot": "Measured front"]
        model.editionTitle = "Before editing"
        let project = root.appendingPathComponent("Locked.sleeveproject")
        model.saveProjectAs(to: project)
        precondition(model.projectURL == project)
        model.editionTitle = "Unsaved changes"
        let run = StudioRun(label: "Earlier result", success: true, workspace: model.captureWorkspace())
        model.runs = [run]
        model.queue = [StudioQueueItem(project: try ProjectFiles.read(otherProject), projectURL: otherProject)]
        let projectID = model.projectID
        let original = try Data(contentsOf: project.appendingPathComponent("Project.json"))
        try files.setAttributes([.posixPermissions: 0o555], ofItemAtPath: project.path)
        defer { try? files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: project.path) }

        let switchAttempts: [() -> Void] = [
            { model.newEdition() }, { model.openProject(otherProject) }, { model.startQueue() },
            { model.viewQueuedItem(model.queue[0].id) }, { model.showRun(run.id) }, { model.loadDemo() }
        ]
        for attempt in switchAttempts {
            attempt()
            precondition(model.errorMessage?.contains("couldn't be saved") == true)
            precondition(model.projectURL == project && model.projectID == projectID)
            precondition(model.editionTitle == "Unsaved changes" && model.inputs.first?.url == source)
            precondition(model.slotNotes["saved-slot"] == "Measured front" && model.runs.first?.id == run.id)
            precondition(!model.queueRunning && model.queue[0].state == .waiting && !model.busy)
        }
        model.errorMessage = nil
        model.editionTitle = "Editing after the alert"
        try await Task.sleep(nanoseconds:1_100_000_000)
        precondition(model.errorMessage == nil && model.projectSaveWork == nil,
                     "Closing the alert or editing retried a failed autosave")
        model.editionTitle = "Unsaved changes"
        let afterFailure = try Data(contentsOf: project.appendingPathComponent("Project.json"))
        precondition(afterFailure == original, "A failed save damaged the existing project")

        let invalidTarget = root.appendingPathComponent("FileInsteadOfFolder.sleeveproject")
        try Data().write(to: invalidTarget)
        model.saveProjectAs(to: invalidTarget)
        precondition(model.errorMessage?.contains("couldn't be saved") == true)
        precondition(model.projectURL == project && !model.recentProjects.contains(invalidTarget))

        try files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: project.path)
        precondition(model.saveExistingProject() && model.errorMessage == nil)
        let saved = try ProjectFiles.read(project)
        precondition(saved.id == projectID && saved.title == "Unsaved changes")
        precondition(saved.workspace.inputs.first?.url == source && saved.runs.first?.id == run.id)
        model.newEdition()
        precondition(model.projectURL == nil && model.inputs.isEmpty)

        model.inputs = [MediaItem(url: source, part: "front")]
        model.editionTitle = "First save retry"
        model.saveProjectAs(to: invalidTarget)
        precondition(model.projectURL == nil && model.errorMessage != nil)
        model.errorMessage = nil
        precondition(!model.newEdition() && model.errorMessage != nil)
        precondition(model.inputs.first?.url == source && model.editionTitle == "First save retry")
        let retry = root.appendingPathComponent("Recovered.sleeveproject")
        model.saveProjectAs(to: retry)
        let recovered = try ProjectFiles.read(retry)
        precondition(recovered.title == "First save retry" && model.errorMessage == nil)
        precondition(model.newEdition() && model.inputs.isEmpty)
    }

    @MainActor static func checkQueuedCopies(_ root:URL, source:URL, reference:URL) async throws {
        let library=root.appendingPathComponent("QueuedCopies")
        let original=StudioModel(libraryDirectory:library)
        let defaults=UserDefaults.standard
        let ring=defaults.bool(forKey:"removeStackRing")
        let template=defaults.string(forKey:"nameTemplate") ?? StudioModel.defaultNameTemplate
        let queuedName="part_test_"+UUID().uuidString
        var files:[URL]=[]
        var expected:[Data]=[]
        for replaced in [false,true] {
            let file=root.appendingPathComponent(replaced ? "Replaced.sleeveproject" : "Changed.sleeveproject")
            original.mode = .colour
            original.inputs=[MediaItem(url:source,part:"sidea")]
            original.resetColourSelection()
            original.referenceURL=reference
            original.outputFolder=root
            original.editionTitle="Queued"
            var settings=original.captureWorkspace()
            settings.removeStackRing = !ring;settings.nameTemplate=queuedName
            original.restoreWorkspace(settings)
            original.saveProjectAs(to:file);original.enqueueCurrent()
            if replaced {
                precondition(original.newEdition())
                original.editionTitle="Replacement"
                original.saveProjectAs(to:file)
            } else {
                original.editionTitle="Newer"
                original.inputs.append(MediaItem(url:reference,part:"front"))
                original.runs.append(StudioRun(label:"New run",success:true,workspace:original.captureWorkspace()))
            }
            precondition(original.newEdition())
            files.append(file.appendingPathComponent("Project.json"))
            expected.append(try Data(contentsOf:files.last!))
        }
        let restored=StudioModel(libraryDirectory:library)
        precondition(restored.pendingCount==2)
        for item in restored.queue {
            restored.viewQueuedItem(item.id)
            precondition(restored.editionTitle=="Queued" && restored.projectURL==nil)
            precondition(restored.nameTemplate==queuedName && restored.removeStackRing != ring)
            restored.editionTitle="Never autosave over the source"
            try await Task.sleep(nanoseconds:950_000_000)
            precondition(restored.saveExistingProject())
        }
        let afterView=try files.map{try Data(contentsOf:$0)}
        precondition(afterView==expected,"Viewing a queue copy overwrote a newer release")
        restored.startQueue();try await waitForIdle(restored)
        precondition(restored.queue.allSatisfy{$0.state == .done && $0.project.workspace.outputs.count==1 && $0.project.workspace.nameTemplate==queuedName && $0.project.workspace.removeStackRing == !ring})
        let afterRun=try files.map{try Data(contentsOf:$0)}
        precondition(afterRun==expected,"Processing a queue copy overwrote a newer release")
        var oldSettings=restored.queue[0].project.workspace
        oldSettings.removeStackRing=nil;oldSettings.nameTemplate=nil
        restored.restoreWorkspace(oldSettings)
        precondition(restored.nameTemplate==template && restored.removeStackRing==ring,"A legacy task inherited the previous task's settings")
        restored.viewQueuedItem(restored.queue[0].id)
        precondition(restored.newEdition() && restored.nameTemplate==template && restored.removeStackRing==ring)
        precondition(defaults.bool(forKey:"removeStackRing")==ring && (defaults.string(forKey:"nameTemplate") ?? StudioModel.defaultNameTemplate)==template)
        // A project replaced externally while the task is still open must also survive autosave.
        let changed=files[0].deletingLastPathComponent()
        restored.openProject(changed)
        try expected[1].write(to:files[0],options:.atomic)
        precondition(!restored.saveExistingProject() && restored.errorMessage != nil)
        let external=try Data(contentsOf:files[0])
        precondition(external==expected[1])
        restored.saveProjectAs(to:root.appendingPathComponent("Separate.sleeveproject"))
        precondition(restored.errorMessage==nil)
    }

    @MainActor static func main() async throws {
        let root=URL(fileURLWithPath:CommandLine.arguments[1]);try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
        let library=root.appendingPathComponent("Library");let out=root.appendingPathComponent("Results");try FileManager.default.createDirectory(at:out,withIntermediateDirectories:true)
        let sample=root.appendingPathComponent("source_sidea.png")
        try FileManager.default.copyItem(at:Bundle.main.resourceURL!.appendingPathComponent("Samples/Sample_sidea.png"),to:sample)
        let originalRef=root.appendingPathComponent("Temporary-reference.png")
        try FileManager.default.copyItem(at:Bundle.main.resourceURL!.appendingPathComponent("Samples/Orange-reference.png"),to:originalRef)
        let sourceHash=SHA256.hash(data:try Data(contentsOf:sample))
        let m=StudioModel(libraryDirectory:library);m.mode = .colour;m.inputs=[MediaItem(url:sample,part:"sidea")];m.selectedID=m.inputs[0].id;m.resetColourSelection();m.referenceURL=originalRef;m.references=[MediaItem(url:originalRef)];m.outputFolder=out;m.editionTitle="Release one";m.strength=0.6
        let project=root.appendingPathComponent("First.sleeveproject");m.projectURL=project;m.saveExistingProject()
        let legacy=root.appendingPathComponent("Legacy.anoukproject");try FileManager.default.copyItem(at:project,to:legacy);let legacyDocument=try ProjectFiles.read(legacy);precondition(legacyDocument.title==m.titleForEdition,"Old project not readable")
        let moved=root.appendingPathComponent("Moved.sleeveproject");try FileManager.default.moveItem(at:project,to:moved)
        try FileManager.default.removeItem(at:originalRef)
        let doc=try ProjectFiles.read(moved);precondition(doc.workspace.selectedID==doc.workspace.inputs[0].id,"Selection ID not kept")
        precondition(FileManager.default.fileExists(atPath:doc.workspace.referenceURL!.path),"Reference not kept in the project")
        m.projectURL=nil;m.openProject(moved);precondition(m.strength==0.6 && m.titleForEdition=="Release one" && m.inputs.count==1)
        m.enqueueCurrent();precondition(m.queue.count==1);let first=m.queue[0].id
        m.strength=0.1;m.editionTitle="Changed later"
        precondition(m.queue[0].project.workspace.strength==0.6 && m.queue[0].project.title=="Release one","Queue settings change along")
        // This is the attached queue case. Changed and replaced projects are tested separately.
        m.strength=0.6;m.editionTitle="Release one"
        let retained=m.queue[0].project.workspace.referenceURL!;precondition(retained.path != doc.workspace.referenceURL!.path && FileManager.default.fileExists(atPath:retained.path))
        m.newEdition();m.mode = .colour;m.inputs=[MediaItem(url:sample,part:"sideb")];m.selectedID=m.inputs[0].id;m.resetColourSelection();m.referenceURL=retained;m.outputFolder=out;m.editionTitle="Release two";m.strength=0.8;m.projectURL=root.appendingPathComponent("Second.sleeveproject");m.saveExistingProject();m.enqueueCurrent()
        let second=m.queue[1].id;m.moveQueuedItem(second,by:-1);precondition(m.queue[0].id==second);m.moveQueuedItem(second,by:1)
        let restarted=StudioModel(libraryDirectory:library);precondition(restarted.pendingCount==2 && !restarted.queueRunning)
        m.startQueue();try await waitForIdle(m)
        precondition(m.queue.count==2 && m.queue.allSatisfy{$0.state == .done},m.errorMessage ?? "Not both jobs finished")
        let firstOut=m.queue[0].project.workspace.outputs[0].url;let secondOut=m.queue[1].project.workspace.outputs[0].url
        precondition(firstOut != secondOut,"Output overwritten")
        precondition(m.queue[0].project.workspace.reviews[firstOut.path]?.audit?.round == true,"No real roundness check")
        precondition(m.queue[0].project.workspace.reviews[firstOut.path]?.audit?.colourApplied == true)
        precondition(!m.queue[0].project.workspace.reviewComplete,"Marked as visually approved automatically")
        precondition(m.queue[0].project.runs.count==1 && m.queue[1].project.runs.count==1,"Edits not kept")
        m.viewQueuedItem(first);let result=m.outputs[0]
        m.updateReview(result){$0.visualApproved=true;$0.nameApproved=true;$0.colourApproved=true;$0.notes="Viewed by hand"};m.saveExistingProject()
        precondition(m.reviewCount==1 && m.queue[0].project.workspace.reviewComplete)
        precondition(m.newEdition())
        let reopened=StudioModel(libraryDirectory:root.appendingPathComponent("OtherLibrary"));reopened.openProject(moved)
        precondition(reopened.reviewCount==1 && reopened.runs.count==1 && reopened.reviews[result.url.path]?.notes=="Viewed by hand","Final check not kept")
        precondition(reopened.selected?.id==result.id,"Selected result lost")
        let handle=try FileHandle(forWritingTo:result.url);try handle.seekToEnd();try handle.write(contentsOf:Data("changed".utf8));try handle.close()
        precondition(reopened.review(for:result).stale && !reopened.review(for:result).completed,"Old approval stays valid after a change")
        precondition(reopened.review(for:result).notes=="Viewed by hand")
        precondition(!m.queue[0].project.workspace.reviewComplete,"Queue shows an old approval")
        reopened.auditCurrentResults();try await waitForIdle(reopened)
        precondition(reopened.errorMessage==nil,reopened.errorMessage ?? "Rechecking failed")
        precondition(reopened.reviews[result.url.path]?.audit?.readable==true && reopened.reviewCount==0,"Checking again takes over an old approval")
        reopened.exportReview();let exported=try FileManager.default.contentsOfDirectory(atPath:result.url.deletingLastPathComponent().path);precondition(exported.contains{$0.hasPrefix("Final-check-")})
        m.queue=[];m.newEdition();m.mode = .colour;m.inputs=[MediaItem(url:root.appendingPathComponent("missing.png"),part:"sidea")];m.selectedID=m.inputs[0].id;m.resetColourSelection();m.referenceURL=retained;m.outputFolder=out;m.editionTitle="Source missing on purpose";m.enqueueCurrent()
        m.newEdition();m.mode = .colour;m.inputs=[MediaItem(url:sample,part:"sidea")];m.selectedID=m.inputs[0].id;m.resetColourSelection();m.referenceURL=retained;m.outputFolder=out;m.editionTitle="Waiting after an error";m.enqueueCurrent();m.startQueue();try await waitForIdle(m)
        precondition(m.queue[0].state == .failed && m.queue[1].state == .waiting && !m.queueRunning,"An error does not stop the queue")
        m.removeQueuedItem(m.queue[0].id);m.startQueue();precondition(m.busy);m.cancel();try await waitForIdle(m)
        precondition(m.queue[0].state == .cancelled && !m.queueRunning,"Stopping not recorded properly")
        var interrupted=m.queue[0];interrupted.state = .running
        try JSONEncoder.studio.encode(StudioLibrary(queue:[interrupted],recentProjects:[moved])).write(to:library.appendingPathComponent("StudioLibrary.json"),options:.atomic)
        let recovered=StudioModel(libraryDirectory:library);precondition(recovered.queue[0].state == .interrupted && !recovered.busy && !recovered.queueRunning,"Interrupted job repeated automatically")
        recovered.retryQueuedItem(recovered.queue[0].id);precondition(recovered.pendingCount==1)
        let scanLibrary=root.appendingPathComponent("ScanRecovery")
        let scanModel=StudioModel(libraryDirectory:scanLibrary)
        scanModel.mode = .scans
        scanModel.inputs=[MediaItem(url:sample,part:"front",group:"front-slot")]
        scanModel.slotNotes=["front-slot":"Orientation test assignment"]
        let interruptedFolder=out.appendingPathComponent("Interrupted")
        let checkpoint=interruptedFolder.appendingPathComponent(".sleeve-resume/0")
        try FileManager.default.createDirectory(at:checkpoint,withIntermediateDirectories:true)
        try Data("{}".utf8).write(to:checkpoint.appendingPathComponent("result.json"))
        scanModel.lastJobFolder=interruptedFolder
        scanModel.saveScanDestination()
        let resumedScan=StudioModel(libraryDirectory:scanLibrary)
        precondition(resumedScan.canResumeScan && resumedScan.resumeScanRequest()["resumeFrom"] as? String == interruptedFolder.path)
        precondition(resumedScan.inputs.first?.url==sample && resumedScan.slotNotes==scanModel.slotNotes)
        let bad=root.appendingPathComponent("Invalid.sleeveproject");try FileManager.default.createDirectory(at:bad,withIntermediateDirectories:true);try Data("not a project".utf8).write(to:bad.appendingPathComponent("Project.json"))
        let previousID=reopened.projectID;reopened.openProject(bad);precondition(reopened.projectID==previousID && reopened.errorMessage != nil,"An invalid project clears the workspace")
        let corruptLibrary=root.appendingPathComponent("CorruptLibrary");try FileManager.default.createDirectory(at:corruptLibrary,withIntermediateDirectories:true);try Data("broken".utf8).write(to:corruptLibrary.appendingPathComponent("StudioLibrary.json"));let corrupt=StudioModel(libraryDirectory:corruptLibrary);precondition(!corrupt.libraryWritable && corrupt.errorMessage != nil)
        // 4 Dec 2026: a CD in the queue was processed as vinyl; the release belongs to the job and the project
        let r=StudioModel(libraryDirectory:root.appendingPathComponent("ReleaseLibrary"));r.inputs=[MediaItem(url:sample,part:"cd")];r.outputFolder=out
        r.discogs="https://www.discogs.com/release/1";r.mediaFormat="cd";r.packaging="cardsleeve";r.releaseYear="2005";r.releaseConfirmed=true
        let cd=try JSONDecoder().decode(StudioProject.self,from:JSONEncoder.studio.encode(r.captureProject()))
        func otherRelease() {r.newEdition();r.discogs="https://www.discogs.com/release/2";r.mediaFormat="vinyl";r.packaging="gatefold";r.releaseYear="2022";r.releaseConfirmed=true}
        otherRelease();precondition(r.outputFolder==StudioModel.chosenOutputFolder,"A new release keeps the save folder of the previous one")
        r.restoreWorkspace(cd.workspace);precondition(r.mediaFormat=="cd" && r.packaging=="cardsleeve" && r.releaseYear=="2005" && r.releaseConfirmed,"Format or packaging not kept")
        var old=cd.workspace;old.mediaFormat=nil;old.packaging=nil;old.releaseYear=nil;old.releaseConfirmed=nil
        otherRelease();r.restoreWorkspace(old);precondition(r.mediaFormat=="auto" && r.packaging=="auto" && r.releaseYear.isEmpty && !r.releaseConfirmed,"An old project takes over the previous release")
        r.suggestStatus="3 slots made";r.clearArrangement();precondition(r.suggestStatus.isEmpty)
        precondition(r.inferredPart("2022_demo_sidea_label.png")=="labela" && r.inferredPart("2022_demo_sidea.png")=="sidea")
        r.loadDemo();precondition(r.inputs.count==1 && !r.inputs[0].url.path.hasPrefix(Bundle.main.bundlePath) && !r.inputs[0].url.path.contains("/Resources/"),"The example is inside the app: the copy makes the signature invalid")
        try await checkProjectSaveFailure(root, source:sample, otherProject:moved)
        try await checkQueuedCopies(root,source:sample,reference:retained)
        let sourceAfter=try Data(contentsOf:sample);precondition(SHA256.hash(data:sourceAfter)==sourceHash,"Source file changed")
        let report:[String:Bool]=["project_reference_survives_cache_removal_and_project_move":true,"selection_settings_results_history_and_reviews_roundtrip":true,"queue_immutable_persistent_and_sequential":true,"queue_reorder_and_distinct_output_folders":true,"queue_pauses_on_worker_failure":true,"cancel_and_restart_recovery":true,"no_automatic_visual_approval":true,"modified_file_invalidates_approval":true,"review_recheck_and_export":true,"corrupt_project_and_queue_do_not_erase_data":true,"failed_save_keeps_workspace_and_retry_persists":true,"source_unchanged":true]
        try JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys]).write(to:root.appendingPathComponent("RESULT.json"));print(String(data:try JSONSerialization.data(withJSONObject:report,options:.prettyPrinted),encoding:.utf8)!)
    }
}
