# Local AI Agent

Local AI Agent 是本機 AI 桌面應用與官方下載網站。網站由 GitHub Pages 部署；桌面程式原始碼位於 `app/`。

## 開發

- 網站入口：`index.html`
- 模型資訊頁：`models.html`
- 桌面程式：`app/`
- Windows 安裝器與 Pages 工作流程：`.github/workflows/`

網站部署由 GitHub Actions 執行。桌面程式依功能安裝 `app/requirements*.txt` 中的依賴，建置與驗證方式以 `app/docs/` 和 CI workflow 為準。

## 限制

CI 通過只代表該 workflow 覆蓋的檢查成功，不等於已在所有 Windows 裝置完成實機驗證。模型權重、第三方套件與外部服務各自適用其授權及政策。

## License

程式碼採 MIT License；第三方資產不包含在此授權範圍內。