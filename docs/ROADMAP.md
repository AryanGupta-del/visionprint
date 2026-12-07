# VisionPrint 2.0 roadmap (status)

Done on branch `visionprint-2.0`:
- Upload validation, ORB+RANSAC alignment, aligned abs-diff + SSIM baseline (`/api/v2/diff`)
- PatchCore-style single-image anomaly detection (`/api/v2/anomaly/train`, `/detect`)
- Domain profiles: industrial, satellite, medical (research only), general
- Dashboard at `/dashboard` (anomaly + comparison pages)

Next: YOLO + U-Net modules, Siamese change model (LEVIR-CD), ensemble layer, GeoTIFF/DICOM loaders,
MVTec AD evaluation (AUROC/AUPRO), run history, React port of the dashboard, Docker update.

Known limits: anomaly threshold is a heuristic (not calibrated); outputs are visual observations,
not proof of cause; medical use is research only.
