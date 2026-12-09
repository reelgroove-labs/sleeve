import AppKit
import ImageIO
import SwiftUI

private struct PixelTileFile: Decodable {
    let title: String
    let output: String
    let source: String?
    let sourceName: String?
    let sourcePoint: [Double]?
    let seam: Bool?
    let note: String?
}

private struct PixelTile: Identifiable {
    let title: String
    let output: CGImage
    let source: CGImage?
    let sourceName: String?
    let sourcePoint: [Double]?
    let seam: Bool?
    let note: String?
    var id: String { title }
}

struct StudioPixelReview: View {
    let item: MediaItem
    @Environment(\.dismiss) private var dismiss
    @Environment(\.displayScale) private var scale
    @State private var tiles: [PixelTile] = []
    @State private var error: String?
    @State private var showingSeams = false
    @State private var showSourcePoint = true

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading) {
                    Text("1:1 inspection").font(.title2.bold())
                    Text(item.title).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Close") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            Text("One image pixel per screen pixel. The matching scan is shown at its own resolution and orientation.")
                .font(.caption).foregroundStyle(.secondary)
            if let error {
                Text(error).foregroundStyle(.orange)
            } else if tiles.isEmpty {
                ProgressView("Matching the source scans…")
            } else {
                if item.seamDetails != nil {
                    Picker("Inspection", selection: $showingSeams) {
                        Text("Edges").tag(false)
                        Text("Marked seams").tag(true)
                    }.pickerStyle(.segmented)
                }
                if showingSeams {
                    Text("Native seam evidence recorded during processing.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if tiles.contains(where: { $0.sourcePoint != nil }) {
                    Toggle("Mark matching point on source", isOn: $showSourcePoint).font(.caption)
                }
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 18) {
                        ForEach(tiles.filter { ($0.seam == true) == showingSeams }) { tile in
                            VStack(alignment: .leading, spacing: 5) {
                                Text(tile.title).font(.headline)
                                if let note = tile.note { Text(note).font(.caption).foregroundStyle(.secondary) }
                                HStack(alignment: .top, spacing: 16) {
                                    VStack(alignment: .leading) {
                                        Text(showingSeams ? "Seam evidence" : "Export").font(.caption)
                                        pixels(tile.output)
                                    }
                                    VStack(alignment: .leading) {
                                        if let source = tile.source {
                                            Text(tile.sourceName ?? "Source scan").font(.caption).lineLimit(1)
                                            pixels(source, marker: showSourcePoint ? tile.sourcePoint : nil)
                                        } else {
                                            Text("No reliable source match at this point.")
                                                .font(.caption).foregroundStyle(.secondary)
                                        }
                                    }.frame(minWidth: 130, alignment: .leading)
                                }
                            }
                        }
                        if showingSeams && !tiles.contains(where: { $0.seam == true }) {
                            Text("No native seam tiles are available for this export.")
                        }
                    }
                }
            }
        }
        .padding(22)
        .frame(minWidth: 680, minHeight: 540)
        .task {
            do {
                let input = item
                tiles = try await Task.detached(priority: .userInitiated) { try Self.load(input) }.value
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private func pixels(_ image: CGImage, marker: [Double]? = nil) -> some View {
        Image(decorative: image, scale: scale)
            .interpolation(.none)
            .background(Color(nsColor: .controlBackgroundColor))
            .overlay {
                if let marker, marker.count == 2 {
                    Circle().strokeBorder(.black, lineWidth: 3)
                        .overlay { Circle().strokeBorder(.yellow, lineWidth: 1.5) }
                        .frame(width: 14, height: 14)
                        .position(x: marker[0] / scale, y: marker[1] / scale)
                        .allowsHitTesting(false)
                }
            }
    }

    nonisolated private static func readImage(_ url: URL) -> CGImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
    }

    nonisolated private static func load(_ item: MediaItem) throws -> [PixelTile] {
        let fm = FileManager.default
        let folder = fm.temporaryDirectory.appendingPathComponent("Sleeve-pixel-review-\(UUID().uuidString)")
        try fm.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: folder) }
        guard let tool = Bundle.main.resourceURL?.appendingPathComponent("Tools/scan_review_tiles.py") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let support = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let runtime = support.appendingPathComponent("com.repriselabs.Sleeve/Runtime/bin/python3")
        var sources = item.scans ?? []
        if sources.isEmpty, let source = item.source { sources = [source.path] }
        let round = ["cd", "cd1", "cd2"].contains(item.part) || item.part.hasPrefix("side") || item.part.hasPrefix("label")
        let process = Process()
        process.executableURL = fm.isExecutableFile(atPath: runtime.path) ? runtime : URL(fileURLWithPath: "/usr/bin/python3")
        let options = (round ? ["--round"] : []) + (item.seamDetails.map { ["--seams", $0] } ?? [])
        process.arguments = [tool.path] + options + [item.url.path, folder.path] + sources
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw NSError(domain: "SleevePixelReview", code: Int(process.terminationStatus),
                          userInfo: [NSLocalizedDescriptionKey: "The image could not be opened for 1:1 inspection."])
        }
        let files = try JSONDecoder().decode([PixelTileFile].self, from: Data(contentsOf: folder.appendingPathComponent("tiles.json")))
        return try files.map { file in
            guard let image = readImage(folder.appendingPathComponent(file.output)) else { throw CocoaError(.fileReadCorruptFile) }
            return PixelTile(title: file.title, output: image,
                             source: file.source.flatMap { readImage(folder.appendingPathComponent($0)) },
                             sourceName: file.sourceName, sourcePoint: file.sourcePoint, seam: file.seam, note: file.note)
        }
    }
}
