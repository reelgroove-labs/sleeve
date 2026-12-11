import Foundation
import Vision
import AppKit
import ImageIO
if CommandLine.arguments.count < 2 { exit(1) }
if CommandLine.arguments.contains("--boxes") || CommandLine.arguments.contains("--fast-boxes") {
  // usage: sleeve_ocr <png> --boxes -> per line: confidence \t text \t corners (tl,tr,br,bl; normalised, origin bottom left)
  let url = URL(fileURLWithPath: CommandLine.arguments[1])
  guard let img = NSImage(contentsOf: url), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
  let req = VNRecognizeTextRequest()
  req.recognitionLevel = CommandLine.arguments.contains("--fast-boxes") ? .fast : .accurate
  req.usesLanguageCorrection = false
  try? VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:]).perform([req])
  for r in (req.results ?? []) {
    if let c = r.topCandidates(1).first {
      let q = [r.topLeft, r.topRight, r.bottomRight, r.bottomLeft].map { String(format: "%.5f,%.5f", $0.x, $0.y) }.joined(separator: ";")
      print("\(c.confidence)\t\(c.string)\t\(q)")
    }
  }
  exit(0)
}
if CommandLine.arguments.contains("--faces") {
  // usage: sleeve_ocr <png> --faces -> JSON: per face the tilt (roll, degrees), yaw, confidence, size (part of the image)
  let url = URL(fileURLWithPath: CommandLine.arguments[1])
  guard let img = NSImage(contentsOf: url), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
  let req = VNDetectFaceRectanglesRequest()
  req.revision = VNDetectFaceRectanglesRequestRevision3
  try? VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:]).perform([req])
  var faces: [[String: Double]] = []
  for f in req.results ?? [] {
    faces.append(["roll": (f.roll?.doubleValue ?? 999) * 180 / .pi, "yaw": (f.yaw?.doubleValue ?? 0) * 180 / .pi,
                  "confidence": Double(f.confidence), "w": Double(f.boundingBox.width), "h": Double(f.boundingBox.height)])
  }
  if let d = try? JSONSerialization.data(withJSONObject: faces), let t = String(data: d, encoding: .utf8) { print(t) }
  exit(0)
}
let barcodeOnly = CommandLine.arguments.contains("--barcodes")
if barcodeOnly || CommandLine.arguments.contains("--identify") {
  let url = URL(fileURLWithPath: CommandLine.arguments[1])
  guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache:false] as CFDictionary),
    let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [kCGImageSourceCreateThumbnailFromImageAlways:true,kCGImageSourceCreateThumbnailWithTransform:true,kCGImageSourceThumbnailMaxPixelSize:2200] as CFDictionary) else {exit(1)}
  var lines:[[String:Any]] = []
  if !barcodeOnly {
    for (degree,orientation):(Int,CGImagePropertyOrientation) in [(0,.up),(90,.right),(180,.down),(270,.left)] {
      let request = VNRecognizeTextRequest()
      request.recognitionLevel = .fast
      request.usesLanguageCorrection = false
      try? VNImageRequestHandler(cgImage:image,orientation:orientation,options:[:]).perform([request])
      for observation in request.results ?? [] {
        if let candidate=observation.topCandidates(1).first {
          lines.append(["text":candidate.string,"confidence":candidate.confidence,"height":observation.boundingBox.height,"rotation":degree])
        }
      }
    }
  }
  let barcodeRequest = VNDetectBarcodesRequest()
  try? VNImageRequestHandler(cgImage:image,options:[:]).perform([barcodeRequest])
  let codes=(barcodeRequest.results ?? []).compactMap{$0.payloadStringValue}
  if let data=try? JSONSerialization.data(withJSONObject:["lines":lines,"barcodes":codes]),let text=String(data:data,encoding:.utf8){print(text)}
  exit(0)
}
// usage: sleeve_ocr <png> -> per line read: orientation \t confidence \t text
// Fast text recognition in all four orientations (0/90/180/270 anticlockwise).
// The script chooses the orientation in which most real words are read.
// (The fast variant does not hang when the Neural Engine is busy.)
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let img = NSImage(contentsOf: url), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
let orients: [(Int, CGImagePropertyOrientation)] = [(0, .up), (90, .right), (180, .down), (270, .left)]
for (deg, o) in orients {
  let req = VNRecognizeTextRequest()
  req.recognitionLevel = .fast
  req.usesLanguageCorrection = false
  try? VNImageRequestHandler(cgImage: cg, orientation: o, options: [:]).perform([req])
  for r in (req.results ?? []) {
    if let c = r.topCandidates(1).first { print("\(deg)\t\(c.confidence)\t\(c.string)") }
  }
}
