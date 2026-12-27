# RTSP Fall Detector API

Zero-GPU fall and posture detection for RTSP cameras, webcams, video files, or still images.
Runs on a Raspberry Pi, a Home Assistant box, or any small Linux machine: each sampled frame is
sent to the [AI Video Analysis pose API](https://aivideoanalysis.com/?ref=github-fall), which returns
17 COCO keypoints, and a small heuristic decides whether a person is down.

No GPU, no model downloads, no CUDA. MIT licensed.

## Quickstart

```bash
pip install -r requirements.txt && export AIVA_API_KEY=ava_live_your_key_here && python3 fall_detector.py --image tests/fixtures/demo-fall.jpg
```

Get an API key at [aivideoanalysis.com](https://aivideoanalysis.com/?ref=github-fall) (prepaid credits, no subscription).

More examples:

```bash
# RTSP camera (Frigate / NVR / IP camera), one frame every 5 seconds
python3 fall_detector.py --source "rtsp://user:pass@192.168.1.50:554/stream1" --interval 5

# USB webcam
python3 fall_detector.py --source 0 --interval 10

# Recorded video file
python3 fall_detector.py --source hallway.mp4 --interval 2 --max-samples 20

# Send a JSON webhook when a fall is confirmed
python3 fall_detector.py --source "rtsp://192.168.1.50:554/stream1" \
  --webhook-url "http://homeassistant.local:8123/api/webhook/fall_detector_a8f3"
```

Each sampled frame prints one JSON line, for example:

```json
{"sample": 3, "time": "2026-12-27T23:30:00Z", "status": "FALL", "people": 1, "processing_ms": 80, "cost_usd": 0.01}
{"event": "fall_detected", "reason": "persisted", "person_id": 0, "torso_angle_deg": 38.8, "aspect_ratio": 1.57, "torso_y": 0.556, "drop_fraction": 0.0, "source": "tests/fixtures/demo-fall.jpg", "time": "2026-12-27T23:30:00Z"}
```

## How the fall heuristic works

For each detected person the script computes three features from the COCO-17 keypoints
(`left_shoulder`, `right_shoulder`, `left_hip`, `right_hip`) and the bounding box:

| Feature | Definition |
| --- | --- |
| `torso_angle_deg` | Angle of the hip-center -> shoulder-center vector from vertical. 0 = upright, 90 = lying flat. |
| `aspect_ratio` | Bounding box `width / height`. Above 1 means wider than tall. |
| `torso_y` | Torso-center height as a fraction of frame height (0 = top, 1 = bottom). |

- **DOWN**: `torso_angle_deg >= 60`, **or** `torso_angle_deg >= 35` and `aspect_ratio >= 1.0`
  (a seated or reclined fall, like the demo image, is tilted but clearly wider than tall).
- **CONFIRMED fall**: the person is DOWN and either
  - **drop**: `torso_y` increased by at least 0.15 of the frame height since the previous sample (rapid descent), or
  - **persisted**: the person stayed DOWN for `--confirm-frames` samples in a row (default 2).
    With a single `--image` there is no history, so DOWN alone counts.
- One alert is sent per fall. The person must be upright again before another alert.

Keypoints with confidence below 0.3 are ignored, and people whose torso is not visible are skipped.
This is a posture heuristic, not a medical device; tune `--confirm-frames` and `--interval` for your camera angle.

## Cost

`POST /v1/pose/image` costs **$0.01 per sampled frame**. Sampling keeps costs small:

| Sampling | Frames / day | Cost / day | Cost / 30 days |
| --- | --- | --- | --- |
| 1 frame / 5 s | 17,280 | $172.80 | ~$5,184 |
| 1 frame / 30 s | 2,880 | $28.80 | ~$864 |
| 1 frame / 60 s | 1,440 | $14.40 | ~$432 |

Tip: point the detector at a sub-stream, or trigger it from motion (for example a Frigate or Home Assistant
motion event) so it only samples while something is happening. Frames are downscaled to 960 px wide before upload.

## Home Assistant webhook example

```yaml
# configuration.yaml
automation:
  - alias: "Fall detected alert"
    trigger:
      - platform: webhook
        webhook_id: fall_detector_a8f3
        allowed_methods: [POST]
        local_only: true
    action:
      - service: notify.mobile_app_phone
        data:
          title: "Possible fall"
          message: "Person {{ trigger.json.person_id }} is down ({{ trigger.json.reason }})."
```

Then run with `--webhook-url http://homeassistant.local:8123/api/webhook/fall_detector_a8f3`.
Use a long, unguessable `webhook_id`. The webhook body is the `fall_detected` JSON event plus a
`text` field, so Slack and Discord incoming webhooks also show a readable message.

## API response fields used

`POST https://api.aivideoanalysis.com/v1/pose/image` with raw image bytes and
`Authorization: Bearer $AIVA_API_KEY` returns:

```json
{
  "model": "rtmpose-coco17",
  "width": 1152,
  "height": 864,
  "people": [
    {
      "id": 0,
      "bbox": [360.84, 377.7, 805.64, 660.25],
      "score": 0.9145,
      "keypoints": [{"name": "nose", "x": 522.42, "y": 400.25, "confidence": 0.8941}, "... 16 more"]
    }
  ],
  "processing_ms": 80,
  "cost_usd": 0.01,
  "request_id": "..."
}
```

Images: JPEG, PNG, or WebP up to 5 MB.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests use real API responses saved in `tests/fixtures/` and need no API key or network.

## License

MIT. See [LICENSE](LICENSE).
