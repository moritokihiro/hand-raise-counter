
# 挙手カウンター

スマートフォンのカメラ映像から
挙手している人数をリアルタイムに検出するWebアプリです。

## Features

- 背面カメラ対応
- リアルタイム挙手人数表示
- 手を下ろすとカウント解除
- 最大挙手人数の記録
- 人物検出枠の表示
- 複数人の姿勢推定
- ブラウザ内で画像処理

## Technology

- HTML
- CSS
- JavaScript
- MediaPipe Pose Landmarker
- GitHub Pages
- GitHub Actions

## Camera

背面カメラを優先して使用します。

スマートフォンを横向きにして、
教室全体が映る位置に設置してください。

## Detection

MediaPipe Pose Landmarker Fullを使用します。

- Maximum poses: 60
- Detection confidence: 0.4
- Presence confidence: 0.4
- Tracking confidence: 0.5
- Inference interval: 200ms

## Deployment

GitHub Pagesを利用します。

Settings > Pages > Build and deployment

Source: GitHub Actions

mainブランチへのpushで自動デプロイされます。

## Privacy

カメラ映像はブラウザ内で処理されます。
アプリ独自のサーバーへの映像送信はありません。

## Limitations

- 遠距離の人物は検出が難しい場合があります。
- 人物の重なりによって検出漏れが発生します。
- 端末の性能によって処理速度が変わります。
- 最大人数はページを開いている間のみ保持されます。
