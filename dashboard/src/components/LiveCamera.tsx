
"use client";

import { useEffect, useRef, useState } from "react";
import { Camera, RotateCw } from "lucide-react";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8001"
).replace(/\/+$/, "");

const HEALTH_POLL_INTERVAL = 2500;

type PipelineHealth = {
  pipeline_status: string;
  camera_status: string;
  frame_ready: boolean;
  error: string | null;
};

export default function LiveCamera() {
  const [health, setHealth] = useState<PipelineHealth | null>(null);
  const [hasFrame, setHasFrame] = useState(false);
  const [streamFailed, setStreamFailed] = useState(false);
  const [streamAttempt, setStreamAttempt] = useState(0);

  const previousAvailability = useRef<boolean | null>(null);

  // Health polling: the next request starts only after the previous one finishes.
  useEffect(() => {
    let active = true;
    let timeoutId: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | null = null;

    const updateHealth = async () => {
      controller = new AbortController();

      try {
        const response = await fetch(`${API_URL}/api/health`, {
          cache: "no-store",
          signal: controller.signal,
        });

        if (!response.ok) {
          throw new Error(`Health request failed: ${response.status}`);
        }

        const nextHealth = (await response.json()) as PipelineHealth;

        if (!active) return;

        const cameraReady =
          nextHealth.pipeline_status === "running" &&
          nextHealth.camera_status === "connected";

        const wasAvailable = previousAvailability.current;

        // Recover the stream when the camera/pipeline becomes available again.
        if (wasAvailable === false && cameraReady) {
          setHasFrame(false);
          setStreamFailed(false);
          setStreamAttempt((attempt) => attempt + 1);
        }

        previousAvailability.current = cameraReady;

        if (cameraReady && nextHealth.frame_ready) {
          setHasFrame(true);
        } else {
          setHasFrame(false);
        }

        setHealth(nextHealth);
      } catch {
        if (!active) return;

        previousAvailability.current = false;
        setHealth(null);
        setHasFrame(false);
      } finally {
        if (active) {
          timeoutId = setTimeout(
            updateHealth,
            HEALTH_POLL_INTERVAL
          );
        }
      }
    };

    void updateHealth();

    return () => {
      active = false;

      if (timeoutId !== undefined) {
        clearTimeout(timeoutId);
      }

      controller?.abort();
    };
  }, []);

  const cameraReady =
    health?.pipeline_status === "running" &&
    health?.camera_status === "connected";

  const pipelineOffline =
    health?.pipeline_status === "error" ||
    health?.pipeline_status === "stopped" ||
    health?.camera_status === "disconnected";

  let message = "Waiting for the first camera frame…";
  let detail =
    "The AI pipeline is starting and preparing the live feed.";

  let state: "loading" | "offline" | "error" = "loading";

  if (streamFailed) {
    message = "Live stream unavailable";
    detail =
      "The camera stream could not be opened. Check the backend and retry.";
    state = "error";
  } else if (health === null) {
    message = "Connecting to camera service…";
    detail = "Waiting for the SmartParking backend.";
  } else if (pipelineOffline) {
    message = "Camera offline";
    detail =
      health.error ?? "The camera or AI pipeline is not running.";
    state = "offline";
  } else if (!cameraReady) {
    message = "Camera is starting…";
    detail = "Waiting for the camera and AI pipeline to become ready.";
  } else if (!hasFrame) {
    message = "Waiting for the first camera frame…";
    detail = "The camera is connected, but no frame is available yet.";
  } else {
    message = "Live camera feed";
    detail = "Annotated frames from the parking detection pipeline.";
  }

  const showOverlay =
    !hasFrame || !cameraReady || streamFailed;

  const isLive =
    hasFrame && cameraReady && !streamFailed;

  const retryStream = () => {
    setStreamFailed(false);
    setHasFrame(false);
    setStreamAttempt((attempt) => attempt + 1);
  };

  return (
    <article className="panel camera-panel">
      <div className="panel-heading camera-panel-heading">
        <div>
          <h3>Live Camera</h3>
          <p>Annotated feed from the parking detection pipeline</p>
        </div>

        <span className={`camera-live-tag${isLive ? " is-live" : ""}`}>
          <span />
          {isLive ? "LIVE" : "CAMERA"}
        </span>
      </div>

      <div className="camera-frame" data-state={state}>
        {/* MJPEG is a continuous multipart response. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          key={streamAttempt}
          src={`${API_URL}/api/camera/stream`}
          alt="Live annotated parking camera"
          onLoad={() => setHasFrame(true)}
          onError={() => {
            setHasFrame(false);
            setStreamFailed(true);
          }}
        />

        {showOverlay && (
          <div
            className="camera-overlay"
            role="status"
            aria-live="polite"
          >
            <div className="camera-overlay-icon">
              <Camera size={24} />
            </div>

            <strong>{message}</strong>
            <span>{detail}</span>

            {streamFailed && (
              <button
                type="button"
                className="camera-retry-button"
                onClick={retryStream}
              >
                <RotateCw size={14} />
                Retry stream
              </button>
            )}
          </div>
        )}
      </div>
    </article>
  );
}
