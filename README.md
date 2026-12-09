# RL Studio — 強化學習視覺化訓練實驗室

一個互動式強化學習（Reinforcement Learning）教學與實驗網站，即時展示代理人（Agent）與環境互動的訓練過程、動態 Q-Table 價值熱力圖、收斂曲線圖表，並附有與訓練步驟同步亮光的 Python 程式碼對照面板。

## 核心功能

- **多環境即時模擬**：
  - **經典迷宮尋路 (GridWorld)**：可直接在畫布點擊自訂牆壁、陷阱、獎勵金幣、起點與終點。
  - **懸崖漫步 (Cliff Walking)**：經典 Sutton & Barto 環境，直觀對比 Off-Policy（Q-Learning）與 On-Policy（SARSA）的風險偏好差異。
  - **倒立擺物理平衡 (CartPole)**：即時物理引擎與離散化 Q-Learning 控制，支援訓練中施加手動左右推力干擾測試韌性。
- **三種核心算法比較**：支援 **Q-Learning**、**SARSA** 與 **Expected SARSA**。
- **自定義超參數**：即時調整學習率 ($\alpha$)、折扣因子 ($\gamma$)、探索率 ($\varepsilon$)、衰減率與步數懲罰。
- **程式碼同步亮光與 Bellman 數值拆解**：訓練過程同步標記執行中的 Python 訓練迴圈段落，並即時代入當前步驟的 $Q(s,a)$、$r$、TD Target 與 TD Error。
- **即時視覺化圖表**：包含回合總獎勵曲線（含移動平均線）、每回合步數與 $\varepsilon$ / 平均 TD Error 雙軸收斂圖。
- **一鍵匯出與部署**：可匯出含有目前參數的完整 Python 訓練腳本與 Q-Table JSON 模型。

## 本地開發

```bash
npm install
npm run dev
```

## 測試與建置

```bash
npx --yes tsx --test src/rl/algorithms.test.ts
npm run build
```

## 部署到 GitHub Pages 公開分享

1. 建立一個新的 GitHub Repository 並推送程式碼：
   ```bash
   git init
   git add .
   git commit -m "Initial commit: RL Studio"
   git branch -M main
   git remote add origin https://github.com/<你的帳號>/<你的儲存庫>.git
   git push -u origin main
   ```
2. 前往 GitHub Repository 的 **Settings → Pages**。
3. 在 **Build and deployment → Source** 選擇 **GitHub Actions**。
4. 專案內建 `.github/workflows/deploy.yml`，每次推送至 `main` 分支時會自動建置並發布網站！
