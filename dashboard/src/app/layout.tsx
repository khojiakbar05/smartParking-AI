import type { Metadata } from "next";
import "../css/monitoring.css";
import "../css/globals.css";
import "../css/dashboard.css";
import "../css/sidebar.css";
import "../css/header.css";
import "../css/stat-card.css";
import "../css/parking-overview.css";
import "../css/analytics.css";
import "../css/activity.css";
import "../css/system-health.css";
import "../css/live-camera.css";

export const metadata: Metadata = {
  title: "SmartParking AI | Dashboard",
  description: "AI-powered smart parking management dashboard",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
