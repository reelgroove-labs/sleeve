import SwiftUI
import AppKit
import Sparkle

@main struct SleeveApp: App {
    @StateObject private var model = StudioModel()
    @NSApplicationDelegateAdaptor(StudioAppDelegate.self) private var delegate
    private let updaterController = SPUStandardUpdaterController(
        startingUpdater: true, updaterDelegate: nil, userDriverDelegate: nil
    )

    var body: some Scene {
        WindowGroup("Sleeve") {
            // Fact (owner): dark mode is unreadable; Sleeve is designed for light.
            StudioView(model:model).frame(minWidth:1100,minHeight:720).preferredColorScheme(.light)
                .handlesExternalEvents(preferring:["*"],allowing:["*"])   // open a project in this window, no second window
                .onAppear { NSApp.appearance=NSAppearance(named:.aqua); delegate.canQuit = {model.saveExistingProject()}; delegate.onQuit = {model.prepareForQuit()}; if CommandLine.arguments.contains("--demo") && model.inputs.isEmpty {model.loadDemo()}
                    // test: --scans <folder> loads those scans at once (like dragging them in)
                    if let i=CommandLine.arguments.firstIndex(of:"--scans"),i+1<CommandLine.arguments.count,model.inputs.isEmpty {model.addURLs(CommandLine.arguments[i+1].split(separator:"|").map{URL(fileURLWithPath:String($0))})}
                    // test: --discogs <link> --dump <file>: load and confirm the release, then write the arrangement every 5 s
                    if let i=CommandLine.arguments.firstIndex(of:"--discogs"),i+1<CommandLine.arguments.count {
                        let link=CommandLine.arguments[i+1]
                        DispatchQueue.main.asyncAfter(deadline:.now()+2){model.discogs=link;model.loadReleaseInfo()}
                        func waitConfirm(_ n:Int){DispatchQueue.main.asyncAfter(deadline:.now()+1){ if model.releaseInfo != nil && !model.releaseLoading {model.confirmRelease()} else if n<60 {waitConfirm(n+1)} }}
                        waitConfirm(0)
                    }
                    if let i=CommandLine.arguments.firstIndex(of:"--dump"),i+1<CommandLine.arguments.count {
                        let path=CommandLine.arguments[i+1]
                        func dump(_ n:Int){DispatchQueue.main.asyncAfter(deadline:.now()+5){
                            let rows=model.inputs.map{["file":$0.url.lastPathComponent,"part":$0.part,"group":$0.group ?? "","reference":$0.reference ? "yes":"no"]}
                            let slots=model.slots.map{["id":$0.id,"part":$0.part,"files":$0.items.map{$0.url.lastPathComponent}.joined(separator:",")]}
                            let all:[String:Any]=["t":n*5,"inputs":rows,"slots":slots,"suggest":model.suggestStatus,"release":model.releaseStatus]
                            if let d=try? JSONSerialization.data(withJSONObject:all,options:.prettyPrinted){try? d.write(to:URL(fileURLWithPath:path+"_\(n*5)s.json"))}
                            if n<24 {dump(n+1)}
                        }}
                        dump(1)
                    } }
        }.defaultSize(width:1380,height:900)
        .commands {
            CommandGroup(after: .appInfo) {
                CheckForUpdatesButton(controller: updaterController)
                    .disabled(model.busy)
            }
            CommandGroup(replacing:.newItem) {
                Button("New Release") {model.newEdition()}.keyboardShortcut("n").disabled(model.busy)
                Button("Open Project…") {model.pickProject()}.keyboardShortcut("o",modifiers:[.command,.shift]).disabled(model.busy)
                Button("Save Project") {if model.projectURL==nil{model.saveProjectAs()}else{model.saveExistingProject()}}.keyboardShortcut("s").disabled(model.busy)
                Button("Add Images…") {model.pickImages()}.keyboardShortcut("o").disabled(model.busy)
            }
            CommandGroup(replacing:.help) {
                Button("Sleeve Help") {model.helpTopic=nil;model.panel = .help}.keyboardShortcut("?")
            }
        }
        Settings { StudioDiscogsSettings() }
    }
}
private struct CheckForUpdatesButton: View {
    let controller: SPUStandardUpdaterController
    @State private var canCheckForUpdates = false

    var body: some View {
        Button("Check for Updates…") { controller.checkForUpdates(nil) }
            .disabled(!canCheckForUpdates)
            .onReceive(controller.updater.publisher(for: \.canCheckForUpdates)) {
                canCheckForUpdates = $0
            }
    }
}

let studioInk = Color(red:0.15,green:0.20,blue:0.20)
let studioAccent = Color(red:0.16,green:0.38,blue:0.33)
let studioPaper = Color(red:0.96,green:0.95,blue:0.92)

struct StudioView: View {
    @ObservedObject var model: StudioModel
    var body: some View {
        VStack(spacing:0) {
            HStack(spacing:14) {
                Image(systemName:"opticaldisc.fill").font(.system(size:30)).foregroundStyle(studioAccent)
                VStack(alignment:.leading,spacing:2) {
                    Text("REPRISE LABS").font(.system(size:10,weight:.bold,design:.rounded)).tracking(2)
                    Text("Sleeve").font(.system(size:22,weight:.semibold,design:.serif))
                }
                Spacer()
                Menu {
                    Button("Open Project…"){model.pickProject()}
                    Button(model.projectURL==nil ? "Save Project…" : "Save As…"){model.saveProjectAs()}
                    ForEach(model.recentProjects,id:\.self){url in Button(url.deletingPathExtension().lastPathComponent){model.openProject(url)}}
                } label:{Label("Project",systemImage:"folder")}.fixedSize().tint(.gray).disabled(model.busy)
                Button{model.showQueue=true} label:{Label("Queue (\(model.pendingCount))",systemImage:"list.bullet.rectangle")}
                Button {model.newEdition()} label:{Label("New Release",systemImage:"plus")}.disabled(model.busy)
                Button {model.helpTopic=nil;model.panel = .help} label:{Label("Help",systemImage:"questionmark.circle")}
            }.padding(.horizontal,24).padding(.vertical,17).background(studioPaper)
            Divider()
            HStack(spacing:0) {
                sidebar.frame(width:190)
                Divider()
                VStack(spacing:0) {
                    HStack {
                        VStack(alignment:.leading,spacing:5) {
                            Text(model.mode.title).font(.system(size:23,weight:.semibold,design:.serif))
                            Text(model.mode.caption).font(.system(size:12)).foregroundStyle(.secondary)
                        }
                        Spacer()
                        if !model.outputs.isEmpty {
                            Picker("Images",selection:Binding(get:{model.showResults},set:{model.selectList($0)})) {
                                Text(model.mode == .colour ? "Originals" : "Sources").tag(false);Text(model.mode == .colour ? "New Colors" : "Results").tag(true)
                            }.pickerStyle(.segmented).labelsHidden().frame(width:205)
                        }
                    }.padding(22)
                    if let item=model.selected {
                        HStack {
                            Group {
                            if mayBeRound(item.part) {Button("Adjust Round Crop…"){model.openCrop(item)}}
                            if model.showResults {Button("Reprocess This Part…"){model.openRetry(item)};Button("Show in Finder"){NSWorkspace.shared.activateFileViewerSelecting([item.url])}.help("Show this file in its results folder")}
                            }.disabled(model.busy || model.queueRunning)
                            if item.previousVersion != nil {Text("Before = previous attempt · After = new attempt").font(.caption).foregroundStyle(.secondary)}
                            Spacer()
                            if model.mode != .colour,model.selectedInput != nil,!model.showResults {
                                if model.mode == .scans {
                                    Toggle("Reference only",isOn:Binding(get:{model.selectedInput?.reference ?? false},set:{model.updateReference($0)}))
                                        .help("Label close-ups and other references are not processed as separate records. Known scan layouts are taken into account.")
                                }
                                Button("Remove from Selection",role:.destructive) {model.removeSelected()}
                            }
                        }.padding(.horizontal,22).padding(.bottom,10).disabled(model.busy)
                    }
                    if model.mode == .scans && model.suggesting {
                        StudioArrangementStatus(suggesting:true,detail:model.suggestStatus)
                            .padding(.horizontal,22).padding(.bottom,10)
                    }
                    preview.frame(maxWidth:.infinity,maxHeight:.infinity)
                    if !model.displayItems.isEmpty {filmstrip}
                }.frame(minWidth:500,maxWidth:.infinity)
                Divider()
                VStack(spacing:0) {ScrollView { inspector.padding(20) }.scrollIndicators(.visible);Divider();saveControls.padding(.horizontal,20).padding(.vertical,14)}.frame(width:302).background(Color(nsColor:.controlBackgroundColor))
            }
            Divider()
            footer
            if model.showLog {
                ScrollView {Text(model.logText.isEmpty ? "The log appears as soon as processing starts." : model.logText).font(.system(size:11,design:.monospaced)).textSelection(.enabled).frame(maxWidth:.infinity,alignment:.leading).padding(12)}.frame(height:140).background(Color(nsColor:.textBackgroundColor))
            }
        }
        .foregroundStyle(studioInk).tint(studioAccent)
        .onAppear{DispatchQueue.main.asyncAfter(deadline:.now()+0.3){NSApp.keyWindow?.makeFirstResponder(nil)}}   // 0.5.61: no cursor in the project name field on opening
        .onOpenURL{url in model.openProject(url)}
        .sheet(item:$model.panel){panel in
            switch panel {
            case .advice:ReleaseAdviceSheet(model:model)
            case .queue:StudioQueueView(model:model)
            case .review:StudioReviewView(model:model)
            case .crop:if let item=model.cropTarget{StudioCircleView(model:model,target:item)}
            case .cdSpots:if let item=model.cropTarget{StudioDustSpotView(model:model,target:item)}
            case .retry:if let item=model.retryTarget{StudioRetryView(model:model,target:item)}
            case .arrange:StudioArrangeView(model:model)
            case .release:ReleaseConfirmSheet(model:model)
            case .help:StudioHelpView(model:model)
            }
        }
        .onDrop(of:["public.file-url"],isTargeted:nil) {providers in
            guard !model.busy else{return false}
            for provider in providers { _ = provider.loadObject(ofClass:URL.self){url,_ in if let url {Task{@MainActor in model.addURLs([url])}}} }
            return true
        }
        .alert("Quick check",isPresented:Binding(get:{model.errorMessage != nil},set:{if !$0{model.errorMessage=nil}})) {
            Button("Got it",role:.cancel){model.errorMessage=nil}
        } message: {Text(model.errorMessage ?? "")}
    }
    var sidebar: some View {
        VStack(alignment:.leading,spacing:7) {
            Text("WORKSPACE").font(.system(size:10,weight:.bold)).tracking(1.6).foregroundStyle(.secondary).padding(.horizontal,10).padding(.bottom,9)
            ForEach(WorkMode.allCases) {mode in
                Button {model.changeMode(mode)} label: {
                    Label(mode.title,systemImage:mode.icon).font(.system(size:13,weight:model.mode==mode ? .semibold : .regular)).frame(maxWidth:.infinity,alignment:.leading).padding(.horizontal,11).padding(.vertical,12)
                        .background(model.mode==mode ? studioAccent.opacity(0.11) : .clear,in:RoundedRectangle(cornerRadius:9))
                }.buttonStyle(.plain).disabled(model.busy)
            }
            if model.reviewBeforeColour != nil {
                Button {model.returnToScanReview()} label:{
                    Label("Back to Final Check",systemImage:"arrow.uturn.backward")
                        .frame(maxWidth:.infinity,alignment:.leading).padding(11)
                }.buttonStyle(.plain).disabled(model.busy || model.queueRunning)
            } else {
                Button{model.showReview=true} label:{VStack(alignment:.leading,spacing:2){Label("Final Check",systemImage:"checklist").lineLimit(1);if model.outputs.isEmpty {Text("After processing").font(.system(size:10)).foregroundStyle(.secondary).padding(.leading,28)}}.frame(maxWidth:.infinity,alignment:.leading).padding(11)}.buttonStyle(.plain).disabled(model.outputs.isEmpty).help(model.outputs.isEmpty ? "Available once there are results to check" : "Check every result")
            }
            if !model.runs.isEmpty {
                Menu("Earlier edits") {ForEach(model.runs.reversed()){run in Button(run.label+" · "+run.date.formatted(date:.abbreviated,time:.shortened)){model.showRun(run.id)}}}.disabled(model.busy)
            }
            // Sleeve 0.5.61: with an empty workspace 'Add images' and the drag tip are in the middle; here only to add more.
            if !model.inputs.isEmpty {
                Divider().padding(.vertical,13)
                Button {model.pickImages()} label:{Label("Add More Images",systemImage:"photo.on.rectangle.angled").frame(maxWidth:.infinity,alignment:.leading)}.buttonStyle(.plain).padding(10).disabled(model.busy)
            }
            Spacer()
            VStack(alignment:.leading,spacing:6) {
                Label("Locally on your Mac",systemImage:"desktopcomputer").font(.system(size:11,weight:.medium))
                Text("Processing runs on this Mac. Only Discogs is looked up online.").font(.system(size:11)).foregroundStyle(.secondary)
            }.padding(12).background(studioPaper,in:RoundedRectangle(cornerRadius:10))
        }.padding(14).padding(.top,14).background(Color(nsColor:.windowBackgroundColor))
    }
    @ViewBuilder var preview: some View {
        if let item=model.selected {
            VStack(spacing:12) {
                if model.mode == .colour {StudioColourResultHeader(model:model)}
                HStack {
                    Text(item.title).font(.system(size:12,weight:.medium)).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    if item.reference {Text("Reference").font(.caption).foregroundStyle(.secondary)}
                    if item.partial {Text("Not finished").font(.caption).foregroundStyle(.orange)}
                    Button {model.openSelected()} label:{Image(systemName:"arrow.up.right.square")}.buttonStyle(.plain).help("Open the full image")
                }
                GeometryReader {geo in
                    ZStack {
                        Checkerboard().clipShape(RoundedRectangle(cornerRadius:14))
                        Group {
                            StudioThumbnail(url:item.url,maxPixel:2000).padding(12)
                            if let beforeURL=model.beforeURL,model.mode == .colour {
                                StudioThumbnail(url:beforeURL,maxPixel:2000).padding(12).frame(width:geo.size.width,height:geo.size.height)
                                    .mask(alignment:.leading){Rectangle().frame(width:geo.size.width*model.compare)}
                                if model.compare>0 && model.compare<1 {
                                    Rectangle().fill(.white).frame(width:2).offset(x:(model.compare-0.5)*geo.size.width)
                                    VStack {HStack{Text("Original");Spacer();Text("New color")}.font(.system(size:11,weight:.semibold)).padding(8).background(.regularMaterial);Spacer()}.padding(12)
                                }
                            }
                        }
                    }
                }
                if model.mode == .colour && model.beforeURL != nil {
                    HStack {Text("Original");Slider(value:Binding(get:{1-model.compare},set:{model.compare=1-$0}),in:0...1);Text("New color")}.font(.caption).padding(.horizontal,30)
                }
                if model.mode == .names,let row=model.selectedProposal {
                    VStack(alignment:.leading,spacing:5) {Text("SUGGESTED NAME").font(.system(size:9,weight:.bold)).tracking(1);Text(row.newName).font(.system(size:12,weight:.medium)).textSelection(.enabled)}.padding(12).frame(maxWidth:.infinity,alignment:.leading).background(studioAccent.opacity(0.08),in:RoundedRectangle(cornerRadius:9))
                }
            }.padding(.horizontal,22).padding(.bottom,18)
        } else {
            VStack(spacing:16) {
                Image(systemName:"opticaldisc").font(.system(size:66,weight:.ultraLight)).foregroundStyle(studioAccent.opacity(0.65))
                Text("Give your scans some room").font(.system(size:29,weight:.medium,design:.serif))
                Text("Choose the images of one release,\nor drag a folder or images here.").font(.system(size:14)).foregroundStyle(.secondary).multilineTextAlignment(.center).lineSpacing(5)
                Button("Choose Images…") {model.pickImages()}.buttonStyle(.borderedProminent).controlSize(.large).disabled(model.busy)
                Button("Try it with sample images") {model.loadDemo()}.buttonStyle(.plain).font(.caption).foregroundStyle(studioAccent).disabled(model.busy)
            }.frame(maxWidth:.infinity,maxHeight:.infinity).padding(30)
        }
    }
    var filmstrip: some View {
        ScrollView(.horizontal) {
            LazyHStack(spacing:12) {
                ForEach(model.displayItems) {item in
                    Button {model.selectedID=item.id} label:{
                        VStack(spacing:6) {
                            ZStack(alignment:.topTrailing) {
                                RoundedRectangle(cornerRadius:7).fill(Color.white)
                                StudioThumbnail(url:item.url,maxPixel:220).padding(5)
                                if item.reference {Image(systemName:"bookmark.fill").font(.caption).padding(4).background(.regularMaterial,in:Circle())}
                            }.frame(width:88,height:80).overlay(RoundedRectangle(cornerRadius:7).stroke(model.selected?.id==item.id ? studioAccent : .clear,lineWidth:2))
                            Text(model.mode == .colour ? partLabel(item.part) : model.showResults ? partLabel(item.part) : item.title).font(.system(size:10)).lineLimit(1).truncationMode(.middle).frame(width:88)
                        }.opacity(item.reference ? 0.65 : 1)
                    }.buttonStyle(.plain)
                }
            }.padding(16)
        }.frame(height:132).background(studioPaper)
    }
    @ViewBuilder var inspector: some View {
        if model.mode == .colour {StudioColourControls(model:model)} else {standardInspector}
    }
    var standardInspector: some View {
        VStack(alignment:.leading,spacing:18) {
            sectionTitle("","Project")
            TextField("Project / release name",text:$model.editionTitle).textFieldStyle(.roundedBorder)
            HStack{Text(model.projectURL?.lastPathComponent ?? "Project not saved yet").lineLimit(1).truncationMode(.middle);Spacer();if model.projectURL != nil {Image(systemName:"externaldrive.badge.checkmark")}}.font(.caption).foregroundStyle(.secondary)
            if model.projectURL != nil || model.projectSaveText != "Not saved yet" {Text(model.projectSaveText).font(.caption).foregroundStyle(.secondary)}
            sectionTitle("01", "Release")
            TextField("Discogs link (optional for scans)",text:$model.discogs).textFieldStyle(.roundedBorder).disabled(model.busy)
            if model.mode == .scans {
                VStack(alignment:.leading,spacing:6) {
                    if let info=model.releaseInfo,model.releaseConfirmed {
                        Text("\(info.artist) – \(info.title)").font(.system(size:13,weight:.semibold))
                        Text([model.releaseYear,info.country,info.formatText,packagingChoices.first{$0.0==model.packaging}?.1 ?? ""].filter{!$0.isEmpty}.joined(separator:" · ")).font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text(model.releaseConfirmed ? "No Discogs release – choose the format and packaging below." : "No release confirmed yet.").font(.caption).foregroundStyle(model.releaseConfirmed ? Color.secondary : Color.orange)
                    }
                    Button(model.releaseInfo==nil ? "Choose Release…" : "Change Release…"){model.panel = .release}.disabled(model.busy || model.inputs.isEmpty)
                    if !model.inputs.isEmpty && (model.discovering || !model.adviceCandidates.isEmpty) {
                        HStack(spacing:6) {
                            if model.discovering {ProgressView().controlSize(.small)}
                            Text(model.discovering ? "Identifying the release…" : "\(model.adviceCandidates.count) possible Discogs releases").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }.padding(10).frame(maxWidth:.infinity,alignment:.leading).background(studioAccent.opacity(0.07),in:RoundedRectangle(cornerRadius:8))
            }
            if model.mode == .scans {
                Text("Format").font(.system(size:12,weight:.semibold))
                Picker("Format",selection:Binding(get:{model.mediaFormat},set:{model.chooseScanFormat($0)})){Text("Automatic").tag("auto");Text("CD").tag("cd");Text("Vinyl").tag("vinyl")}
                    .pickerStyle(.segmented).labelsHidden().disabled(model.busy)
                Text(model.mediaFormat=="auto" ? "From the Discogs link, or CD when there is a CD slot." : "You chose \(model.mediaFormat=="cd" ? "CD" : "vinyl"): Sleeve cuts to those sizes, with or without Discogs.").font(.caption).foregroundStyle(.secondary)
                Text("Packaging").font(.system(size:12,weight:.semibold))
                Picker("Packaging",selection:Binding(get:{model.packaging},set:{model.chooseScanPackaging($0)})) {
                    Text("From Discogs").tag("auto")
                    ForEach(packagingOptions(for:model.mediaFormat),id:\.0) {Text($0.1).tag($0.0)}
                }.labelsHidden().tint(.gray).disabled(model.busy)
            }
            if model.mode == .scans {
                sectionTitle("02", "Arrangement")
                Text(model.inputs.isEmpty ? "Choose images first." : model.arrangementSummary).font(.caption).foregroundStyle(.secondary)
                if !model.suggesting && !model.suggestStatus.isEmpty {
                    StudioArrangementStatus(suggesting:false,detail:model.suggestStatus)
                }
                Button("Arrange Scans…"){model.openArrangement()}.disabled(model.inputs.isEmpty).help("Drag the scans into slots: Front, Back, Side A, Side B …")
            }
            if model.mode == .scans {
                sectionTitle("03", "Processing Options")
                if model.mediaFormat != "cd" {
                    Text("Vinyl").font(.system(size:12,weight:.semibold))
                    Toggle(isOn:$model.lightCorrection){VStack(alignment:.leading,spacing:2){Text("Transparent vinyl");Text("Turns on light correction: no scanner stripes or darker patches on clear vinyl. Covers are not changed.").font(.caption).foregroundStyle(.secondary)}}
                    Toggle(isOn:$model.enlargeLabel){VStack(alignment:.leading,spacing:2){Text("Enlarge paper label by 1 mm");Text("Retouch: covers the old label edge (+2 mm diameter, centre hole kept). Off keeps the measured size.").font(.caption).foregroundStyle(.secondary)}}
                }
                if model.mediaFormat != "vinyl" {
                    Text("CD").font(.system(size:12,weight:.semibold))
                    Toggle(isOn:$model.removeStackRing){VStack(alignment:.leading,spacing:2){Text("Remove stacking ring");Text("Off: only the 16 mm centre hole is transparent and the clear ring stays as scanned. On: the clear plastic is made transparent too, up to the print. A disc with print on that clear plastic keeps its ring.").font(.caption).foregroundStyle(.secondary)}}
                }
                if model.mediaFormat != "vinyl" {
                    Text("Local reference photos").font(.system(size:12,weight:.semibold))
                    ForEach([false, true], id: \.self) { disc in
                        let photo = disc ? model.processDisc : model.processCover
                        HStack {
                            Button(disc ? "Choose CD Photo…" : "Choose Front Cover Photo…") {
                                model.chooseProcessPhoto(disc: disc)
                            }
                            if let photo {
                                Button {
                                    if disc { model.processDisc = nil } else { model.processCover = nil }
                                } label: { Image(systemName: "xmark.circle") }
                                .accessibilityLabel(disc ? "Remove CD photo" : "Remove front cover photo")
                                Text(photo.lastPathComponent).lineLimit(1)
                            }
                        }.disabled(model.busy || model.suggesting)
                    }
                    Text("With a local photo, Process uses the selected photos and skips Discogs lookup and naming.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Text("File names").font(.system(size:12,weight:.semibold))
                Toggle("Name files from Discogs",isOn:model.usesLocalProcessPhotos ? .constant(false) : $model.useNames).disabled(model.usesLocalProcessPhotos)
                if model.useNames && !model.usesLocalProcessPhotos {
                    TextField("Name pattern",text:$model.nameTemplate,axis:.vertical).lineLimit(1...3).textFieldStyle(.roundedBorder).font(.system(size:11,design:.monospaced))
                    HStack {
                        Menu("Add Part") {ForEach(nameTemplateTokens,id:\.self){token in Button(token){model.nameTemplate=(model.nameTemplate.trimmingCharacters(in:.whitespaces).isEmpty ? token : model.nameTemplate+"_"+token)}}}.fixedSize().tint(.gray)
                        Spacer()
                        if model.nameTemplate != StudioModel.defaultNameTemplate {Button("Reset"){model.nameTemplate=StudioModel.defaultNameTemplate}}
                    }.font(.caption)
                    Text("Example: "+nameTemplatePreview(model.nameTemplate)).font(.system(size:10,design:.monospaced)).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true).textSelection(.enabled)
                }
            }
            if model.mode != .scans && !model.inputs.isEmpty {
                VStack(alignment:.leading,spacing:7) {
                    HStack {
                        if model.discovering {ProgressView().controlSize(.small)}
                        Text(model.discovering ? "Identify Release…" : model.adviceCandidates.isEmpty ? "Find the Release" : "\(model.adviceCandidates.count) possible Discogs releases").font(.caption).foregroundStyle(.secondary)
                    }
                    Button("View Release Suggestions…"){model.panel = .advice}
                }
            }
            if model.mode == .names {
                sectionTitle("02","Part")
                if let item=model.selectedInput,!model.showResults {
                    Text(item.title).font(.caption).lineLimit(2)
                    Picker("Part",selection:Binding(get:{model.selectedInput?.part ?? "front"},set:{model.updateSelectedPart($0)})) {ForEach(partChoices,id:\.self){Text(partLabel($0)).tag($0)}}.labelsHidden()
                }
                Text("Choose the part for each image.").font(.caption).foregroundStyle(.secondary)
                sectionTitle("03","Names")
                TextField("Extra variant (optional)",text:$model.variant).textFieldStyle(.roundedBorder)
                Button("Fetch Suggested Names") {model.previewNames()}.disabled(model.busy || model.discogs.isEmpty || model.inputCount==0)
                if !model.proposals.isEmpty {Label("\(model.proposals.count) name\(model.proposals.count==1 ? "" : "s") to review",systemImage:"checkmark.circle").font(.caption).foregroundStyle(studioAccent)}
            }
        }.font(.system(size:12)).disabled(model.busy)
    }
    var saveControls: some View {
        VStack(alignment:.leading,spacing:8) {
            sectionTitle(model.mode == .colour ? "03" : "04",model.mode == .colour ? (model.reflecting ? "Save Copies" : "Save New Color") : "Save")
            if model.mode == .colour {
                Label("Next to the source images",systemImage:"folder")
            } else {
            Button {model.chooseOutput()} label:{HStack{Image(systemName:"folder");Text(model.outputFolder.map{$0.deletingLastPathComponent().lastPathComponent+" › "+$0.lastPathComponent} ?? "Choose an Output Folder…").lineLimit(1).truncationMode(.head);Spacer();Image(systemName:"chevron.down").font(.caption2)}}.help(model.outputFolder?.path ?? "").disabled(model.busy)
            }
            // Sleeve 0.5.60: more compact (the settings above fell off screen): one line of explanation, queue and project side by side
            Text(model.mode == .colour ? "File names end in _color. Originals are kept." : "New subfolder for every run. Originals are kept.").font(.caption).foregroundStyle(.secondary).lineLimit(1)
            Button {model.start()} label:{Text(model.mode == .scans ? (model.canResumeScan ? "Resume Processing" : "Process Scans") : model.mode == .colour ? model.colourActionTitle : "Save with New Names").frame(maxWidth:.infinity).padding(.vertical,3)}.buttonStyle(.borderedProminent).controlSize(.large).disabled(!model.canStart)
            HStack {
                Button("Add to Queue"){model.enqueueCurrent()}.disabled(!model.canStart || model.reviewBeforeColour != nil).help("Add this task to the queue")
                Spacer()
                if model.projectURL==nil {Button("Save as Project…"){model.saveProjectAs()}}
            }.font(.caption)
            if model.demo {Text("These are reduced sample images for trying out the app.").font(.caption).foregroundStyle(.secondary)}
        }.font(.system(size:12)).disabled(model.busy)
    }
    var footer: some View {
        VStack(alignment:.leading,spacing:8) {
            if model.busy {
                TimelineView(.periodic(from:.now,by:1)) {context in
                    VStack(alignment:.leading,spacing:7) {
                        HStack {
                            let active=model.partTimers.count
                            if active>0 {Text(active==1 ? partLabel(model.partTimers[0].part) : "\(active) parts in progress").fontWeight(.semibold)}
                            else if model.activePartCount>1 {Text("\(model.activePartCount) parts in progress").fontWeight(.semibold)}
                            else if let index=model.currentPart,let total=model.totalParts {Text(model.progressPhase=="Final Check" ? "File \(index) of \(total) checking" : "Part \(index) of \(total)").fontWeight(.semibold)}
                            else {Text(model.completedParts>0 ? "Finishing" : "Preparing").fontWeight(.semibold)}
                            if model.mode == .scans,let total=model.totalParts {Text("· \(model.completedParts) of \(total) parts processed").foregroundStyle(.secondary)}
                            Spacer()
                            if let start=model.startedAt {Text("Total time "+durationText(context.date.timeIntervalSince(start))).monospacedDigit()}
                        }.font(.system(size:12))
                        HStack {
                            if model.activePartCount>1,let index=model.currentPart {Text("Part \(index) ·").foregroundStyle(.secondary)}
                            Text(model.progressPhase.isEmpty ? "Preparing" : model.progressPhase)
                            Spacer()
                            if model.partTimers.isEmpty,model.progressPhase != "Processing parts",let start=model.phaseStartedAt {Text("This step "+durationText(context.date.timeIntervalSince(start))).monospacedDigit().foregroundStyle(.secondary)}
                        }.font(.system(size:12))
                        ForEach(model.partTimers) { timer in
                            HStack {
                                Text(partLabel(timer.part))
                                Spacer()
                                Text(durationText(context.date.timeIntervalSince(timer.started))).monospacedDigit()
                            }.font(.caption).foregroundStyle(.secondary)
                        }
                        if let progress=model.measuredProgress {
                            ProgressView(value:progress,total:1).progressViewStyle(.linear).tint(studioAccent).scaleEffect(x:1,y:2).frame(height:10).accessibilityLabel("Measured progress of the current step")
                            HStack {Text("\(Int((progress*100).rounded()))% of this step");if let done=model.progressUnitsDone,let total=model.progressUnitsTotal {Text("· \(done) / \(total)")}}.font(.caption).monospacedDigit().foregroundStyle(.secondary)
                        } else {
                            ProgressView().progressViewStyle(.linear).tint(studioAccent).scaleEffect(x:1,y:2).frame(height:10).accessibilityLabel("Step running, percentage unknown")
                            Text("Working · no reliable percentage is available for this step.").font(.caption).foregroundStyle(.secondary)
                        }
                        if !model.progressDetail.isEmpty {Text(model.progressDetail).font(.caption).foregroundStyle(.secondary)}
                        if let last=model.lastProgressAt,context.date.timeIntervalSince(last)>20 {Text("Last progress update "+durationText(context.date.timeIntervalSince(last))+" ago. Remaining time can't be estimated reliably yet.").font(.caption).foregroundStyle(.secondary)}
                    }
                }
            }
        HStack(spacing:12) {
            if model.busy {ProgressView().controlSize(.small)} else {Image(systemName:model.cancelled ? "stop.circle" : "circle.fill").font(.system(size:9)).foregroundStyle(model.errorMessage != nil ? .orange : studioAccent)}
            Text(model.stateText).font(.system(size:12)).lineLimit(2)
            Spacer()
            if model.busy {Button("Stop Processing",role:.destructive){model.cancel()}}
            if model.lastJobFolder != nil {Button("Show in Finder"){model.revealOutput()}.help("Open the results folder of the last run")}
            Button{model.showLog.toggle()} label:{Label("Log",systemImage:"text.alignleft")}.buttonStyle(.plain).font(.caption)
        }
        }.padding(.horizontal,22).padding(.vertical,13).background(studioPaper)
    }
}
struct Checkerboard: View {
    var body:some View {
        Canvas {context,size in
            context.fill(Path(CGRect(origin:.zero,size:size)),with:.color(Color(red:0.91,green:0.91,blue:0.89)))
            let step:CGFloat=18
            for y in 0...Int(size.height/step) {for x in 0...Int(size.width/step) where (x+y)%2==0 {context.fill(Path(CGRect(x:CGFloat(x)*step,y:CGFloat(y)*step,width:step,height:step)),with:.color(.white.opacity(0.65)))}}
        }
    }
}

@MainActor final class StudioAppDelegate: NSObject, NSApplicationDelegate {
    var canQuit: (() -> Bool)?
    var onQuit: (() -> Void)?
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        (canQuit?() ?? true) ? .terminateNow : .terminateCancel
    }
    func applicationWillTerminate(_ notification: Notification) {onQuit?()}
}

struct StudioThumbnail: View {
    let url: URL
    let maxPixel: Int
    @State private var loaded: NSImage?
    @State private var failed = false
    var body: some View {
        ZStack {
            if let loaded {Image(nsImage:loaded).resizable().scaledToFit()}
            else if failed {Image(systemName:"photo.badge.exclamationmark").foregroundStyle(.secondary)}
            else {ProgressView().controlSize(.small)}
        }.task(id:url.path+String(maxPixel)+(fileFingerprint(url) ?? "")) {
            loaded=nil;failed=false
            let result: NSImage? = await withCheckedContinuation { continuation in
                ThumbnailStore.worker.async {
                    let image=autoreleasepool {ThumbnailStore.shared.image(url,maxPixel:maxPixel)}
                    continuation.resume(returning:image)
                }
            }
            guard !Task.isCancelled else{return}
            loaded=result;failed=result==nil
        }
    }
}

/// Sleeve 0.5.61: parts of the name template and an example, same rules as scan_name.template()
/// (unknown parts do not count, without 'part' it goes at the end, nothing valid = default).
let nameTemplateTokens=["year","title","format","label","country","colour","variant","catno","date","artist","part"]
@MainActor func nameTemplatePreview(_ template:String)->String {
    let sample=["year":"2016","title":"hotel_new_york","format":"vinyl","label":"musiconvinyl","country":"","colour":"red","variant":"red","catno":"movlp1575","date":"20160620","artist":"anouk","part":"sidea"]
    var parts=template.trimmingCharacters(in:.whitespaces).lowercased().replacingOccurrences(of:" ",with:"_").split(separator:"_").map(String.init).filter{nameTemplateTokens.contains($0)}
    if parts.isEmpty {parts=StudioModel.defaultNameTemplate.split(separator:"_").map(String.init)}
    if !parts.contains("part") {parts.append("part")}
    return parts.compactMap{sample[$0]}.filter{!$0.isEmpty}.joined(separator:"_")
}

/// Heading of a step in the right column; an empty number gives a heading without a number (Project).
func sectionTitle(_ number:String,_ title:String)->some View {
    HStack(spacing:8){if !number.isEmpty {Text(number).font(.system(size:10,weight:.semibold)).foregroundStyle(studioAccent)};Text(title).font(.system(size:13,weight:.semibold))}
}
/// Only a record or a disc has a round crop; a scan without a part can still be one.
func mayBeRound(_ part:String)->Bool {part=="unknown" || part.hasPrefix("side") || part.hasPrefix("cd")}
