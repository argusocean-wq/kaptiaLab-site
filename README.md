# Local AI Agent

Local AI Agent 是以 Windows 桌面為主要目標的本機 AI 助手。此 Repository 同時包含官方網站、桌面應用程式、安裝器與自動化驗證流程。

## 專案結構

- `/`：官方產品網站與模型支援目錄（GitHub Pages）。
- `/app/`：Windows 桌面程式、安裝器、CLI、Attach、Cloud Compute、VS Code 整合、測試與技術文件。
- `/.github/workflows/`：官網部署、應用程式驗證與 Windows 安裝器建置。

## 開發與驗證

請先閱讀 [桌面應用程式說明](app/README.md) 與 [安裝器文件](app/docs/UPTP.md)。以 GitHub Actions 的實際結果作為自動化驗證依據；CI 通過不等同於所有 Windows 裝置、GPU、WebView2 與第三方模型均已完成實機驗收。

Cloud Compute Worker 需要部署到使用者自行管理且具備 Docker 的主機；本 Repository 不會代替使用者建立雲端主機或承擔運算費用。Sandbox 的隔離能力與限制請以 `app/docs/` 的安全文件為準。

## 授權

專案程式碼採 MIT License，詳見 [LICENSE](LICENSE)。第三方套件、模型權重與外部資料仍受各自授權條款約束。
