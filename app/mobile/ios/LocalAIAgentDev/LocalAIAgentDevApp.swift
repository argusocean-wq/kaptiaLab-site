import SwiftUI

/// Local AI Agent dev (iOS).
/// Thin WKWebView shell around the shared chat UI (app/mobile/shared/index.html).
/// Inference runs on the desktop LAA local server over the LAN; there is no
/// on-device inference in this dev build.
@main
struct LocalAIAgentDevApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
