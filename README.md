# auto-video-editor

獨立的自動化旅遊精華短片剪輯模組（5-Stage Pipeline），可作為 Git Submodule 嵌入主專案或獨立部署至 Cloud Run Jobs。

## 功能特色

1. **Stage 1 — 素材載入與正規化**：掃描本機資料夾內的相片（自動修正 EXIF 旋轉與讀取拍攝時間）與短片（擷取時長與代表幀）。
2. **Stage 2 — 去重與視覺特徵分析**：使用 `ImageHash` 去除連拍重複照、`OpenCV` 過濾模糊照，並支援 **Google Cloud Vision API**（人臉微笑分數、焦點座標、地標辨識、場景標籤）或離線 `local` 模式。
3. **素材數量自動分級與時間長度驅動選材**：預設 `--duration auto` 會依去重後有效素材數量自動決定產出片長（`<15` 張延後至下次觸發、`15–29` 張產出 `30s`、`30–49` 張產出 `60s`、`>=50` 張產出 `90s`，亦可自訂門檻或以 `--duration <秒數>` 手動指定），並搭配 `--pace` 與 `--scenic-ratio` 控制節奏與純風景照比例。
4. **Stage 3 — AI 導演編排**：支援 **Gemini API**（`4 > 3.8 > 3.6 > 3.5` 自動降級鏈，預設 `gemini-4-hydrogen`）輸出結構化 `EditDecisionList`（起承轉合選片、短片高潮裁切、BGM 匹配），亦提供離線 `local` 測試模式。
5. **Stage 4 — 音樂高潮截取與鼓點吸附**：使用 `librosa` RMS 能量曲線截取最熱血區間，並透過 Beat Tracking 將片段轉場吸附至重拍鼓點。
6. **Stage 5 — 智慧直式渲染 (`1080x1920`)**：直式素材依主體焦點智慧裁切並套用 Ken Burns 運鏡；橫式素材自動加上同圖高斯模糊襯底；搭配 Pillow 渲染中文字幕片頭、地標標籤與片尾 Credits。

## 安裝與設定

```powershell
cd modules/auto-video-editor
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\pip install -e . --no-deps
```

複製 `.env.example` 為 `.env` 並填入您的 API 金鑰與 GCP 憑證路徑：

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-4-hydrogen
GOOGLE_APPLICATION_CREDENTIALS=./credentials/gcp-service-account.json
```

## 使用方式

### 1. 完整 AI 模式（自動 30/60/90 秒分級 + Cloud Vision + Gemini）
```powershell
.\.venv\Scripts\python -m auto_video_editor `
  --input "C:\path\to\your\photos" `
  --duration auto `
  --pace balanced `
  --scenic-ratio 0.35 `
  --title "和歌山之旅 DAY 01" `
  --subtitle "2027 Wakayama Travel" `
  --vision gcp `
  --director gemini
```

### 2. 純本機離線測試模式（無須 API 金鑰）
```powershell
.\.venv\Scripts\python -m auto_video_editor `
  --input "C:\path\to\your\photos" `
  --duration 20 `
  --vision local `
  --director local
```

## 執行測試

```powershell
.\.venv\Scripts\pytest -v
```

## 推送至獨立遠端 GitHub Repo（Submodule 管理）

```powershell
cd modules/auto-video-editor
git remote set-url origin https://github.com/<your-username>/auto-video-editor.git
git push -u origin main
```

接著在主專案根目錄更新 `.gitmodules` 中的 `url` 並執行 `git submodule sync`。
