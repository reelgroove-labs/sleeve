import SwiftUI

// Discogs token (owner, 2 Dec 2026): in its own file, readable by the user only (600), not in the keychain.
// The app is signed ad hoc, so the keychain asked for the password again after every build and at every processing
// step. The token is only for reading Discogs.
enum StudioDiscogsCredential {
    static var file: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("com.repriselabs.Sleeve", isDirectory: true).appendingPathComponent("discogs-token")
    }

    static func token() -> String? {
        guard let text = try? String(contentsOf: file, encoding: .utf8) else { return nil }
        let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    static func environment() -> [String: String] {
        var values = ProcessInfo.processInfo.environment
        if let value = token() { values["SLEEVE_DISCOGS_TOKEN"] = value }
        return values
    }

    static func save(_ token: String) -> Bool {
        do {
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(token.utf8).write(to: file, options: .atomic)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
            return true
        } catch { return false }
    }

    static func remove() -> Bool {
        do {
            if FileManager.default.fileExists(atPath: file.path) { try FileManager.default.removeItem(at: file) }
            return true
        } catch { return false }
    }
}

struct StudioDiscogsSettings: View {
    @State private var token = ""
    @State private var status = StudioDiscogsCredential.token() == nil ? "No token saved." : "A token is saved."

    var body: some View {
        Form {
            Link("Open Discogs developer settings", destination: URL(string: "https://www.discogs.com/settings/developers")!)
            SecureField("Personal access token", text: $token)
            HStack {
                Button("Save Token") {
                    let ok = StudioDiscogsCredential.save(token.trimmingCharacters(in: .whitespacesAndNewlines))
                    if ok { token = "" }
                    status = ok ? "Saved (only readable by you)." : "Couldn't save the token."
                }.disabled(token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                Button("Remove Token") {
                    status = StudioDiscogsCredential.remove() ? "Token removed." : "Couldn't remove the token."
                }
            }
            Text(status)
        }.padding(24).frame(width: 440)
    }
}
