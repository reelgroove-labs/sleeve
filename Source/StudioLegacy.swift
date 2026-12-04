import Foundation

/// Names that Sleeve wrote before 0.5.70. They are only read, never written, so older projects and folders keep working.
enum StudioLegacy {
    static let colourCopy = "_(?:color|kleur)"                  // end of the name of a colour copy
    static let referencesFile = ".anouk-referenties.json"
    static let partsFile = "Studio-onderdelen.json"
    private static let words = [("Scans verwerken","scans"),("Kleur aanpassen","colour"),("Namen aanpassen","names"),
                                ("useStand","useOrientation"),("GOED","GOOD"),("TWIJFEL","DOUBT"),("FOUT","FAILED")]
    /// A saved project or queue with today's words (only whole JSON strings are replaced).
    static func upgrade(_ data:Data)->Data {
        guard var text=String(data:data,encoding:.utf8) else{return data}
        for (old,new) in words {text=text.replacingOccurrences(of:"\""+old+"\"",with:"\""+new+"\"")}
        return Data(text.utf8)
    }
    /// The arrangement saved in a folder, under its own or its old name.
    static func references(in folder:URL)->Data? {
        (try? Data(contentsOf:folder.appendingPathComponent(".sleeve-references.json"))) ?? (try? Data(contentsOf:folder.appendingPathComponent(referencesFile)))
    }
}
