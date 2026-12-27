#!/usr/bin/env python3
"""Zero-GPU fall detector for RTSP cameras, webcams, video files, or still images.
Samples one frame every N seconds, sends it to POST https://api.aivideoanalysis.com/v1/pose/image,
and applies a fall heuristic to the 17 COCO keypoints. Optionally POSTs a JSON webhook
(Home Assistant, Slack, Discord, ...) when a fall is confirmed."""
import argparse, json, math, os, sys, time
import requests

API_URL = "https://api.aivideoanalysis.com/v1/pose/image"
MIN_CONFIDENCE = 0.3  # keypoints below this confidence are ignored


def _midpoint(kps, left, right):
    pts = [(kps[n]["x"], kps[n]["y"]) for n in (left, right)
           if n in kps and kps[n].get("confidence", 0) >= MIN_CONFIDENCE]
    return tuple(sum(c) / len(pts) for c in zip(*pts)) if pts else None


def analyze_person(person, frame_height):
    """Posture features for one person, or None if the torso is not visible.
    torso_angle_deg: hip-center -> shoulder-center angle from vertical (0 = upright, 90 = flat).
    aspect_ratio:    bounding box width / height (> 1 means wider than tall).
    torso_y:         torso-center height as a fraction of frame height (grows toward the floor)."""
    kps = {kp["name"]: kp for kp in person.get("keypoints", [])}
    shoulders, hips = _midpoint(kps, "left_shoulder", "right_shoulder"), _midpoint(kps, "left_hip", "right_hip")
    if not shoulders or not hips or not frame_height:
        return None
    dx, dy = shoulders[0] - hips[0], hips[1] - shoulders[1]  # image y grows downward
    x1, y1, x2, y2 = person["bbox"]
    return {"person_id": person.get("id"), "torso_angle_deg": round(math.degrees(math.atan2(abs(dx), abs(dy))), 1),
            "aspect_ratio": round((x2 - x1) / (y2 - y1), 2) if y2 > y1 else 0.0,
            "torso_y": round((shoulders[1] + hips[1]) / 2 / frame_height, 3)}


class FallDetector:
    """Fall heuristic.
    DOWN: torso tilted >= down_angle from vertical, OR tilted >= tilted_angle AND the bounding
          box is wider than tall (aspect_ratio >= 1.0).
    CONFIRMED fall: the person is DOWN and either
      * DROP:      the torso center fell >= drop_fraction of the frame height since the previous
                   sample (rapid descent), or
      * PERSISTED: the person stayed DOWN for confirm_frames samples in a row (still down).
                   With a single --image there is no history, so DOWN alone counts.
    One alert per fall; the person must be upright again before the next alert."""

    def __init__(self, confirm_frames=2, single_image=False, down_angle=60.0, tilted_angle=35.0, drop_fraction=0.15):
        self.confirm_frames, self.single_image, self.tracks = confirm_frames, single_image, {}
        self.down_angle, self.tilted_angle, self.drop_fraction = down_angle, tilted_angle, drop_fraction

    def update(self, result):
        """Feed one /v1/pose/image response; return the confirmed-fall events."""
        events, seen = [], set()
        for person in result.get("people", []):
            f = analyze_person(person, result.get("height"))
            if not f:
                continue
            seen.add(f["person_id"])
            t = self.tracks.setdefault(f["person_id"], {"torso_y": None, "down_count": 0, "alerted": False})
            drop = f["torso_y"] - t["torso_y"] if t["torso_y"] is not None else 0.0
            t["torso_y"] = f["torso_y"]
            if not (f["torso_angle_deg"] >= self.down_angle or
                    (f["torso_angle_deg"] >= self.tilted_angle and f["aspect_ratio"] >= 1.0)):
                t.update(down_count=0, alerted=False)
                continue
            t["down_count"] += 1
            reason = "drop" if drop >= self.drop_fraction else (
                "persisted" if self.single_image or t["down_count"] >= self.confirm_frames else None)
            if reason and not t["alerted"]:
                t["alerted"] = True
                events.append({"event": "fall_detected", "reason": reason, **f, "drop_fraction": round(drop, 3)})
        self.tracks = {pid: t for pid, t in self.tracks.items() if pid in seen}
        return events


def sample_frames(source, interval, max_width=960):
    """Yield JPEG bytes sampled every 'interval' seconds from an RTSP stream, webcam, or video file."""
    import cv2  # lazy import so the heuristic can be unit-tested without OpenCV

    src = int(source) if source.isdigit() else source
    is_file = isinstance(src, str) and "://" not in src
    cap, index, next_sample = cv2.VideoCapture(src), 0, 0.0
    step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 25.0) * interval)))
    while cap.isOpened():
        ok, frame = cap.read()  # always read live streams so buffered frames never go stale
        if not ok:
            break
        if is_file:
            take, index = index % step == 0, index + 1
        else:
            take = time.monotonic() >= next_sample
            next_sample = time.monotonic() + interval if take else next_sample
        if take:
            if frame.shape[1] > max_width:
                frame = cv2.resize(frame, (max_width, int(frame.shape[0] * max_width / frame.shape[1])))
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                yield jpeg.tobytes()
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="RTSP URL, webcam index (e.g. 0), or video file")
    src.add_argument("--image", help="single JPEG/PNG/WebP image to check")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between sampled frames (default 5)")
    ap.add_argument("--webhook-url", help="POST JSON here on a confirmed fall")
    ap.add_argument("--confirm-frames", type=int, default=2, help="DOWN samples in a row to confirm (default 2)")
    ap.add_argument("--max-samples", type=int, default=0, help="stop after N samples (0 = unlimited)")
    args = ap.parse_args()
    api_key = os.environ.get("AIVA_API_KEY")
    if not api_key:
        sys.exit("Set AIVA_API_KEY (get a key at https://aivideoanalysis.com/?ref=github-fall)")

    detector = FallDetector(confirm_frames=args.confirm_frames, single_image=bool(args.image))
    if args.image:
        frames = [open(args.image, "rb").read()]
    else:
        frames = sample_frames(args.source, args.interval)
    spent, count = 0.0, 0
    for jpeg in frames:
        count += 1
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            resp = requests.post(API_URL, data=jpeg, timeout=30, headers={
                "Authorization": "Bearer " + api_key, "Content-Type": "application/octet-stream"})
            if resp.status_code != 200:
                raise RuntimeError(f"API HTTP {resp.status_code}: {resp.text[:200]}")
            result = resp.json()
        except (requests.RequestException, RuntimeError) as exc:
            print(f"sample {count}: {exc}", file=sys.stderr)
            if "HTTP 401" in str(exc) or "HTTP 402" in str(exc):
                sys.exit(1)
            continue
        spent += result.get("cost_usd", 0)
        events = detector.update(result)
        print(json.dumps({"sample": count, "time": now, "status": "FALL" if events else "ok",
                          "people": len(result.get("people", [])),
                          "processing_ms": result.get("processing_ms"), "cost_usd": result.get("cost_usd")}))
        for event in events:
            event.update(source=args.image or args.source, time=now)
            print(json.dumps(event))
            if args.webhook_url:  # "text" makes Slack/Discord webhooks show a readable message
                body = dict(event, text=f"Fall detected (person {event['person_id']})")
                try:
                    requests.post(args.webhook_url, json=body, timeout=10).raise_for_status()
                except requests.RequestException as exc:
                    print(f"webhook failed: {exc}", file=sys.stderr)
        if args.max_samples and count >= args.max_samples:
            break
    print(json.dumps({"samples": count, "total_cost_usd": round(spent, 4)}))


if __name__ == "__main__":
    main()
