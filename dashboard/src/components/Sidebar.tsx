"use client";

import {
  LayoutDashboard,
  CarFront,
  Camera,
  ChartNoAxesCombined,
  Settings,
  ParkingSquare,
  ChevronLeft,
  CircleHelp,
} from "lucide-react";

const navigation = [
  { label: "Overview", icon: LayoutDashboard, active: true },
  { label: "Parking Lots", icon: ParkingSquare, active: false },
  { label: "Live Cameras", icon: Camera, active: false },
  { label: "Analytics", icon: ChartNoAxesCombined, active: false },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-icon">
          <CarFront size={23} />
        </div>
        <div className="brand-copy">
          <strong>SmartParking</strong>
          <span>AI MANAGEMENT</span>
        </div>
        <button className="sidebar-collapse" aria-label="Collapse sidebar">
          <ChevronLeft size={17} />
        </button>
      </div>

      <div className="sidebar-section-label">WORKSPACE</div>

      <nav className="sidebar-nav">
        {navigation.map(({ label, icon: Icon, active }) => (
          <a
            href="#"
            key={label}
            className={`nav-link${active ? " active" : ""}`}
            aria-current={active ? "page" : undefined}
          >
            <Icon size={19} strokeWidth={1.8} />
            <span>{label}</span>
            {label === "Live Cameras" && (
              <span className="nav-live-dot" />
            )}
          </a>
        ))}
      </nav>

      <div className="sidebar-bottom">
        <div className="sidebar-section-label">PREFERENCES</div>
        <a href="#" className="nav-link">
          <Settings size={19} strokeWidth={1.8} />
          <span>Settings</span>
        </a>
        <a href="#" className="nav-link">
          <CircleHelp size={19} strokeWidth={1.8} />
          <span>Help & Support</span>
        </a>

        <div className="sidebar-version">
          <span className="version-indicator" />
          <span>SmartParking AI</span>
          <span className="version-number">v1.0</span>
        </div>
      </div>
    </aside>
  );
}