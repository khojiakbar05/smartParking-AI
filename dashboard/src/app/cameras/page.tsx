"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  Camera,
  Cpu,
  RefreshCw,
  Video,
} from "lucide-react";

import Sidebar from "@/components/Sidebar";
import Header from "@/components/Header";
import LiveCamera from "@/components/LiveCamera";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8001"
).replace(/\/+$/, "");

type Health = {
  pipeline_status: string;
  camera_status: string;
  ready: boolean;
  frame_ready: boolean;
  last_update: string | null;
  error: string | null;
};

type ParkingSnapshot = {
  timestamp: string | null;
  summary?: {
    total_slots?: number;
    available_slots?: number;
    occupied_slots?: number;
    unknown_slots?: number;
    vehicle_count?: number;
  };
};

export default function CamerasPage() {
  const [health, setHealth] = useState<Health | null>(null);
  const [snapshot, setSnapshot] = useState<ParkingSnapshot | null>(null);
  const [lastChecked, setLastChecked] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let active = true;
    let timeoutId: number | undefined;
    let controller: AbortController | null = null;

    const poll = async () => {
      if (!active) return;

      controller = new AbortController();

      try {
        const [healthResponse, parkingResponse] = await Promise.all([
          fetch(`${API_URL}/api/health`, {
            cache: "no-store",
            signal: controller.signal,
          }),
          fetch(`${API_URL}/api/parking/status`, {
            cache: "no-store",
            signal: controller.signal,
          }),
        ]);

        if (!healthResponse.ok) {
          throw new Error(`Health request failed: ${healthResponse.status}`);
        }

        const healthData: Health = await healthResponse.json();
        const parkingData = parkingResponse.ok
          ? ((await parkingResponse.json()) as ParkingSnapshot)
          : null;

        if (!active) return;

        setHealth(healthData);
        setSnapshot(parkingData);
        setLastChecked(new Date().toISOString());
      } catch {
        if (active) {
          setHealth(null);
          setSnapshot(null);
        }
      } finally {
        if (active) {
          timeoutId = window.setTimeout(() => void poll(), 2500);
        }
      }
    };

    void poll();

    return () => {
      active = false;
      if (timeoutId !== undefined) window.clearTimeout(timeoutId);
      controller?.abort();
    };
  }, [refreshKey]);

  const pipelineOnline = health?.pipeline_status === "running";
  const cameraOnline = health?.camera_status === "connected";
  const systemReady = pipelineOnline && cameraOnline && health?.ready;

  const metrics = [
    {
      label: "Camera connection",
      value: health?.camera_status ?? "Checking",
      description: "Physical camera connection state",
      icon: Video,
      online: cameraOnline,
    },
    {
      label: "AI pipeline",
      value: health?.pipeline_status ?? "Checking",
      description: "Parking detection and classification",
      icon: Cpu,
      online: pipelineOnline,
    },
    {
      label: "Frame processing",
      value: health?.frame_ready ? "Receiving frames" : "Waiting",
      description: "Latest camera frame availability",
      icon: Activity,
      online: Boolean(health?.frame_ready),
    },
  ];

  return (
    <div className="dashboard-shell">
      <Sidebar />

      <main className="dashboard-main">
        <Header />

        <div className="dashboard-content monitoring-page">
          <section className="monitoring-heading">
            <div>
              <div className="page-eyebrow">
                <Camera size={15} />
                CAMERA MONITORING
              </div>
              <h2>Live Cameras</h2>
              <p>
                Monitor the live camera feed and the AI parking detection
                pipeline.
              </p>
            </div>

            <div className={`monitoring-status ${systemReady ? "online" : "offline"}`}>
              <span />
              {systemReady ? "System online" : "System not ready"}
            </div>
          </section>

          <section className="camera-monitor-grid">
            <div className="camera-monitor-main">
              <LiveCamera />
            </div>

            <aside className="panel camera-info-panel">
              <div className="panel-heading">
                <div>
                  <h3>Camera information</h3>
                  <p>Current connection details</p>
                </div>
                <Camera size={19} className="muted-icon" />
              </div>

              <div className="camera-info-item">
                <span>Camera status</span>
                <strong className={cameraOnline ? "monitoring-green" : "monitoring-red"}>
                  {health?.camera_status ?? "Unavailable"}
                </strong>
              </div>

              <div className="camera-info-item">
                <span>Pipeline status</span>
                <strong className={pipelineOnline ? "monitoring-green" : "monitoring-red"}>
                  {health?.pipeline_status ?? "Unavailable"}
                </strong>
              </div>

              <div className="camera-info-item">
                <span>Latest inference</span>
                <strong>
                  {health?.last_update
                    ? new Date(health.last_update).toLocaleTimeString()
                    : "Not available"}
                </strong>
              </div>

              <div className="camera-info-item">
                <span>Last page check</span>
                <strong>
                  {lastChecked
                    ? new Date(lastChecked).toLocaleTimeString()
                    : "Checking"}
                </strong>
              </div>

              {health?.error && (
                <div className="camera-error-message">
                  {health.error}
                </div>
              )}

              <button
                type="button"
                className="monitoring-refresh-button"
                onClick={() => setRefreshKey((value) => value + 1)}
              >
                <RefreshCw size={15} />
                Refresh status
              </button>
            </aside>
          </section>

          <section className="camera-system-section">
            <div className="monitoring-section-heading">
              <div>
                <h3>System diagnostics</h3>
                <p>Live status reported by the SmartParking API</p>
              </div>
              <span className="monitoring-live-label">
                <span />
                LIVE
              </span>
            </div>

            <div className="camera-diagnostics-grid">
              {metrics.map(({ label, value, description, icon: Icon, online }) => (
                <article className="panel camera-diagnostic-card" key={label}>
                  <div className="camera-diagnostic-top">
                    <div className="stat-icon blue">
                      <Icon size={20} />
                    </div>
                    <span className={`diagnostic-indicator ${online ? "online" : "offline"}`} />
                  </div>
                  <span>{label}</span>
                  <strong>{value}</strong>
                  <p>{description}</p>
                </article>
              ))}
            </div>
          </section>

          <section className="panel camera-snapshot-panel">
            <div className="panel-heading">
              <div>
                <h3>Latest parking snapshot</h3>
                <p>Values from the latest successful inference</p>
              </div>
            </div>

            <div className="camera-snapshot-grid">
              <div>
                <span>Total slots</span>
                <strong>{snapshot?.summary?.total_slots ?? "—"}</strong>
              </div>
              <div>
                <span>Available</span>
                <strong>{snapshot?.summary?.available_slots ?? "—"}</strong>
              </div>
              <div>
                <span>Occupied</span>
                <strong>{snapshot?.summary?.occupied_slots ?? "—"}</strong>
              </div>
              <div>
                <span>Vehicles detected</span>
                <strong>{snapshot?.summary?.vehicle_count ?? "—"}</strong>
              </div>
            </div>
          </section>

          <footer className="dashboard-footer">
            <span>SmartParking AI</span>
            <span>Live camera monitoring</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
