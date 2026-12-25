"use client";

import { useEffect, useRef, useState } from "react";
import { Camera, RotateCw } from "lucide-react";

const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8001")
  .replace(/\/+$/, "");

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
  const previousPipelineState = useRef<string | null>(null);

  useEffect(() => {
    let active = true;

    const updateHealth = async () => {
      try {
        const response = await fetch(`${API_URL}/api/health`, {
          cache: "no-store",
        });
        if (!response.ok) throw new Error("Health request failed");

        const nextHealth = (await response.json()) as PipelineHealth;
        if (!active) return;

        const previousState = previousPipelineState.current;
        if (
          previousState !== null &&
          ["error", "stopped"].includes(previousState) &&
          nextHealth.pipeline_status === "running"
        ) {
          setHasFrame(false);
          setStreamFailed(false);
          setStreamAttempt((attempt) => attempt + 1);
        }
        previousPipelineState.current = nextHealth.pipeline_status;
        if (nextHealth.frame_ready) setHasFrame(true);
        setHealth(nextHealth);
      } catch {
        if (active) setHealth(null);
      }
    };

    void updateHealth();
    const intervalId = window.setInterval(() => void updateHealth(), 2500);

    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, []);

  const pipelineOffline =
    health?.pipeline_status === "error" ||
    health?.pipeline_status === "stopped" ||
    health?.camera_status === "disconnected";

  let message = "Waiting for the first camera frame…";
  let detail = "The AI pipeline is starting and preparing the live feed.";
  let state: "loading" | "offline" | "error" = "loading";

  if (streamFailed) {
    message = "Live stream unavailable";
    detail = "The camera stream could not be opened. Check the backend and retry.";
    state = "error";
  } else if (health === null) {
    message = "Connecting to camera service…";
    detail = "Waiting for the SmartParking backend.";
  } else if (pipelineOffline) {
    message = "Camera offline";
    detail = health.error ?? "The camera or AI pipeline is not running.";
    state = "offline";
  } else if (hasFrame) {
    message = "Live camera feed";
    detail = "Annotated frames from the parking detection pipeline.";
  }

  return (
    <article className="panel camera-panel">
      <div className="panel-heading camera-panel-heading">
        <div>
          <h3>Live Camera</h3>
          <p>Annotated feed from the parking detection pipeline</p>
        </div>
        <span className={`camera-live-tag${hasFrame && !pipelineOffline ? " is-live" : ""}`}>
          <span />
          {hasFrame && !pipelineOffline ? "LIVE" : "CAMERA"}
        </span>
      </div>

      <div className="camera-frame" data-state={state}>
        {/* MJPEG is a continuous multipart response, which next/image cannot optimize. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          key={streamAttempt}
          src={`${API_URL}/api/camera/stream`}
          alt="Live annotated parking camera"
          onLoad={() => setHasFrame(true)}
          onError={() => setStreamFailed(true)}
        />
        {(!hasFrame || pipelineOffline || streamFailed) && (
          <div className="camera-overlay" role="status" aria-live="polite">
            <div className="camera-overlay-icon">
              <Camera size={24} />
            </div>
            <strong>{message}</strong>
            <span>{detail}</span>
            {streamFailed && (
              <button
                className="camera-retry-button"
                onClick={() => {
                  setStreamFailed(false);
                  setHasFrame(false);
                  setStreamAttempt((attempt) => attempt + 1);
                }}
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
