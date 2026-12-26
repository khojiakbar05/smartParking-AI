"use client";

import { useEffect, useState } from "react";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export default function CamerasPage() {
  const [health, setHealth] = useState("Checking...");
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    async function checkCameraService() {
      try {
        const response = await fetch(`${API_URL}/api/health`, {
          cache: "no-store",
        });

        if (!response.ok) {
          throw new Error(`API returned ${response.status}`);
        }

        if (active) {
          setHealth("Connected");
          setError("");
        }
      } catch (err) {
        if (active) {
          setHealth("Disconnected");
          setError(
            err instanceof Error ? err.message : "Connection failed"
          );
        }
      }
    }

    void checkCameraService();

    return () => {
      active = false;
    };
  }, []);

  return (
    <main className="min-h-screen bg-[#080b14] p-8 text-white">
      <div className="mx-auto max-w-6xl">
        <h1 className="text-3xl font-bold">Camera Management</h1>

        <p className="mt-2 text-gray-400">
          SmartParkingAI camera monitoring.
        </p>

        <section className="mt-8 rounded-xl border border-white/10 bg-white/5 p-6">
          <h2 className="text-lg font-semibold">AI Backend Connection</h2>

          <p className="mt-3">
            Status:{" "}
            <span
              className={
                health === "Connected"
                  ? "text-green-400"
                  : "text-yellow-400"
              }
            >
              {health}
            </span>
          </p>

          {error && (
            <p className="mt-2 text-sm text-red-400">{error}</p>
          )}
        </section>
      </div>
    </main>
  );
} 