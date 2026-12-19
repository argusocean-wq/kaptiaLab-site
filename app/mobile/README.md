# Local AI Agent 手機 dev 版（APK / IPA）

開發版（dev），不是正式發布。手機端**不做裝置端推論**：介面連線到你電腦上的
LAA 本地伺服器（OpenAI 相容 `/v1/models`、`/v1/chat/completions` 串流）聊天。
桌面 LAA 需先在設定頁啟動本地伺服器並開啟對外連線，手機與電腦在同一區網，
在 App 內填電腦的區網位址（例如 `http://192.168.1.10:1234`）與 API key（有設定才填）。

共用介面：`shared/index.html`（Android WebView 與 iOS WKWebView 共用同一份）。

## Android（APK dev）

- 專案：`android/`（Kotlin + WebView，`applicationId lab.kaptia.localai.dev`，
  versionName `0.1.0-dev`）。建置時 Gradle 會把 `shared/` 複製進 assets。
- 建置需求：JDK 17、Android SDK（API 34）、Gradle 8.7+，或直接用 Android Studio
  開啟 `android/` 資料夾。
- 建置：`android/build_apk.sh`（缺工具會明示缺什麼），產出
  `android/app/build/outputs/apk/debug/app-debug.apk`。
- 安裝：把 APK 傳到手機開啟安裝（需允許「安裝未知應用程式」）；debug 簽章，
  僅供開發測試。
- 限制：dev 版允許區網明文 HTTP 連桌面伺服器（`usesCleartextTraffic`），
  正式版必須收斂；無裝置端推論、無離線模型、無推播。

## iOS（IPA dev）

- 專案：`ios/LocalAIAgentDev.xcodeproj`（SwiftUI + WKWebView，
  bundle id `lab.kaptia.localai.dev`，iOS 16+）。
- 建置需求：Mac + Xcode 15+。IPA 必須經 Apple 簽章，本 repo 不附憑證：
  1. 用 Xcode 開啟專案，Signing & Capabilities 選你的 Apple ID / 團隊
     （免費 Apple ID 可簽自己的裝置，效期 7 天；付費 Apple Developer
     Program 可用 TestFlight / Ad Hoc 分發）。
  2. 連接 iPhone 直接 Run 安裝到自己的裝置；或 Product → Archive →
     Distribute App 匯出 IPA（Ad Hoc / Development）。
  3. 未簽章或他人簽章的 IPA 無法直接安裝到一般 iPhone，不要期待側載。
- 限制：同 Android，無裝置端推論；`NSAllowsLocalNetworking` 僅供 dev 區網連線。

## 誠實狀態

- 本機（Linux VM）無 JDK/Android SDK/Xcode，APK 與 IPA **尚未實際建置驗證**；
  專案骨架與共用介面已附檢查測試（`app/tests/test_mobile_dev.py`）。
- 官網下載區的 APK dev / IPA dev 入口指向 `./downloads/` 下的檔案，
  檔案需建置後人工上傳，未上傳前下載會失敗，官網已標示開發版警告。
