import Security
import SwiftUI

enum StudioDiscogsCredential {
    private static let key: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "com.repriselabs.Sleeve.Discogs",
        kSecAttrAccount as String: "API token"
    ]

    static func environment() -> [String: String] {
        var values = ProcessInfo.processInfo.environment
        var query = key
        query[kSecReturnData as String] = true
        var result: CFTypeRef?
        if SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess,
           let data = result as? Data {
            values["SLEEVE_DISCOGS_TOKEN"] = String(data: data, encoding: .utf8)
        }
        return values
    }

    static func save(_ token: String) -> OSStatus {
        let data = Data(token.utf8)
        let attributes = [kSecValueData as String: data]
        let status = SecItemUpdate(key as CFDictionary, attributes as CFDictionary)
        guard status == errSecItemNotFound else { return status }
        return SecItemAdd(key.merging(attributes) { _, value in value } as CFDictionary, nil)
    }

    static func remove() -> OSStatus {
        let status = SecItemDelete(key as CFDictionary)
        return status == errSecItemNotFound ? errSecSuccess : status
    }
}

struct StudioDiscogsSettings: View {
    @State private var token = ""
    @State private var status = ""

    var body: some View {
        Form {
            Link("Open Discogs developer settings", destination: URL(string: "https://www.discogs.com/settings/developers")!)
            SecureField("Personal access token", text: $token)
            HStack {
                Button("Save Token") {
                    let result = StudioDiscogsCredential.save(token.trimmingCharacters(in: .whitespacesAndNewlines))
                    if result == errSecSuccess { token = "" }
                    status = result == errSecSuccess ? "Saved in Keychain." : "Couldn't save the token in Keychain (\(result))."
                }.disabled(token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                Button("Remove Token") {
                    let result = StudioDiscogsCredential.remove()
                    status = result == errSecSuccess ? "Token removed." : "Couldn't remove the token from Keychain (\(result))."
                }
            }
            if !status.isEmpty { Text(status) }
        }.padding(24).frame(width: 440)
    }
}
